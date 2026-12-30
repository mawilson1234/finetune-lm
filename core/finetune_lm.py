import logging
logging.basicConfig(
	format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
	datefmt="%m/%d/%Y %H:%M:%S",
	level=logging.INFO
)
logger = logging.getLogger(__name__)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)

import math

import os
import re
import gzip
import json
import types
import torch
import random
import optuna
import tempfile
import loss_classes
import transformers
transformers.utils.logging.set_verbosity_error()

import data_preprocessing

import numpy as np

from glob import glob
from copy import deepcopy
from tqdm import tqdm, trange
from PyPDF2 import PdfMerger
from typing import *
from dataset import Dataset
from transformers import (
	AutoConfig,
	AutoTokenizer,
	AutoModelForMaskedLM,
	AutoModelForCausalLM,
	AutoModelForSeq2SeqLM,
)
from transformers.utils.generic import ModelOutput
from torch.utils.data import DataLoader

from contextlib import nullcontext
from torch.profiler import profile, ProfilerActivity, record_function

from tqdm.contrib.logging import logging_redirect_tqdm

# we need to do this in a try block so that this 
# isn't imported lazily, since we'll access the 
# vars of the module to find the plot functions later
try:
	import optuna.visualization
finally:
	pass

if __name__ == '__main__':
	from parser import parse_args_into_dataclasses
	from constants import *
	from data_evaluation import get_model_task
	from model_arguments import ModelArguments
	from optimization_arguments import OptimizationArguments
	from data_training_arguments import DataTrainingArguments
else:
	from .parser import parse_args_into_dataclasses
	from .constants import *
	from .data_evaluation import get_model_task
	from .model_arguments import ModelArguments
	from .optimization_arguments import OptimizationArguments
	from .data_training_arguments import DataTrainingArguments

# workaround for a bug in pytorch with b200 GPUs
# this shouldn't have a negative effect on other GPUs afaik.
# many thanks to John6666 at https://discuss.huggingface.co/t/
# fine-tuning-gemma-4-12b-on-gpu-produces-nan-grads/193226
if torch.cuda.is_available():
	torch.backends.cuda.enable_cudnn_sdp(False)

def set_seed(seed: int) -> None:
	'''
	Set all random seeds.
	'''
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)

def finetune_model(
	model: Union[AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForSeq2SeqLM],
	tokenizer: AutoTokenizer,
	train_dataset: Dataset,
	validation_dataset: Dataset,
	model_args: ModelArguments,
	data_args: DataTrainingArguments,
	trial: optuna.trial.Trial = None,
) -> float:
	'''
	Finetunes a language model.
	
	params:
	model (AutoModelForCasualLM): the model to finetune.
	tokenizer (AutoTokenizer): the tokenizer for the model.
	train_dataset (Dataset): the training dataset.
	validation_dataset (Dataset): the validation dataset.
	data_args (DataTrainingArguments): additional DataTrainingArguments.
									   see DataTrainingArguments for details.
	
	returns:
		float: the best loss on the validation dataset
	'''
	def compute_loss(
		outputs: ModelOutput,
		labels: torch.Tensor,
		losses_to_compute: list = [loss_classes.OutputsDefaultLoss()],
		loss_reduction_fn: Callable = sum,
	) -> torch.Tensor:
		'''
		Computes loss on language model outputs according to the DataTrainingArguments settings
		
			params:
				outputs (MaskedLMOutput): outputs from a masked language model
				eval (bool)				: whether the model is being evaluated or trained on the basis of
										  the loss. for eval/dev sets, we never use the KL baseline loss,
										  since we are interested in measuring overfitting to the generalization sets
			
			returns:
				loss (torch.Tensor)		: if using KL divergence loss, add KL divergence loss to the original model's outputs loss
										  KL divergence loss is defined at class initialization according to passed options
										  otherwise, return the original model loss
		'''
		losses = []
		for loss in losses_to_compute:
			with record_function(f'compute_loss_{loss.__class__.__name__}') if data_args.do_profile else nullcontext():
				losses.append(loss(outputs, labels))
		
		# losses = [loss(outputs, labels) for loss in losses_to_compute]
		loss_names = [loss.__class__.__name__ for loss in losses_to_compute]
		
		# set the individual losses as attributes
		# on the outputs so we can have access to them later.
		outputs['losses'] = {}
		for loss, loss_name in zip(losses, loss_names):
			outputs.losses[loss_name] = loss
		
		with record_function('reduce_losses') if data_args.do_profile else nullcontext():
			losses_reduced = loss_reduction_fn(torch.stack(losses))
		
		outputs.loss = losses_reduced
		return outputs.loss
	
	with record_function('setup_losses') if data_args.do_profile else nullcontext():
		losses = {}
		for dataset_type in data_args.loss_classes:
			losses[dataset_type] = []
			for klass in data_args.loss_classes[dataset_type]:
				# we load these from the data_args directly rather than the kwargs
				# within it to make it easier to (since that way we don't have to
				# have optuna set values nested inside other things, but can instead
				# just suggest a value directly on any attr of the data_args.
				kwargs = {
					key: getattr(data_args, f'{dataset_type}_{klass.__name__}_{key}')
					for key in data_args.loss_classes_kwargs.get(dataset_type, {}).get(klass.__name__, {})
				}
				losses[dataset_type].append(klass(model=model, tokenizer=tokenizer, **kwargs))
	
	with record_function('setup_model_callbacks_train') if data_args.do_profile else nullcontext():
		model_callbacks = {}
		for when_to_run_callbacks in model_args.model_callbacks:
			model_callbacks[when_to_run_callbacks] = model_args.model_callbacks[when_to_run_callbacks]
			if model_callbacks[when_to_run_callbacks] and not isinstance(model_callbacks[when_to_run_callbacks], list):
				model_callbacks[when_to_run_callbacks] = [model_callbacks[when_to_run_callbacks]]
			
			if model_callbacks[when_to_run_callbacks]:
				model_callbacks[when_to_run_callbacks] = [
					callback(
						model=model, tokenizer=tokenizer,
						**model_args.model_callbacks_kwargs.get(when_to_run_callbacks, {}).get(callback.__name__, {})
					)
					for callback in model_callbacks[when_to_run_callbacks]
				]
	
	for dataset_type in data_args.evaluation_fns:
		if not isinstance(data_args.evaluation_fns[dataset_type], list):
			data_args.evaluation_fns[dataset_type] = [data_args.evaluation_fns[dataset_type]]
	
	# make sure we don't run into directory conflicts.
	# somehow, this does happen rarely if we run in parallel, even
	# with microseconds included.
	os.makedirs(data_args.output_dir, exist_ok=True)
	
	# save arguments to file for reproduceability
	with open(os.path.join(data_args.output_dir, 'config.txt'), 'at') as out_file:
		_ = out_file.write(
			f'Model parameters: {model_args}\n\n'
			f'Data parameters: {data_args}\n\n\n'
		)
	
	# this makes optimization easier, since optuna can more easily set the stuff
	# not nested. So, we unpack them here and replace the values in the dict
	# with the values set to the dataclass. It's ugly since we're duplicating the 
	# info in multiple places, but it works.
	with record_function('setup_optimizer') if data_args.do_profile else nullcontext():
		optimizer_kwargs = {k: getattr(data_args, k) for k in data_args.train_optimizer_kwargs}
		if 'lr' in optimizer_kwargs:
			optimizer_kwargs['lr'] = optimizer_kwargs['lr'] * data_args.gradient_accumulation_steps
		
		optimizer = data_args.train_optimizer(params=model.parameters(), **optimizer_kwargs)
	
	dataloader = dict(
		train=DataLoader(
			train_dataset.dataset,
			batch_size=data_args.per_device_train_batch_size,
			collate_fn=data_preprocessing.pad_batch
		),
		validation=DataLoader(
			validation_dataset.dataset,
			batch_size=data_args.per_device_validation_batch_size,
			collate_fn=data_preprocessing.pad_batch
		),
	)
	
	if trial is None:
		metrics = data_args.results_container_fns.get('train', lambda: [])()
	
	logger.info(f'Beginning training ({data_args.min_epochs=}).')
	with logging_redirect_tqdm(), trange(data_args.epochs) as epochs:
		patience_counter = 0
		best_dev_loss = float('inf')
		best_epoch = 0
		
		with record_function('run_model_callbacks_pre_training') if data_args.do_profile else nullcontext():
			for callback in model_callbacks.get('pre_training', []):
				callback(epoch=None, batch=None)
		
		for epoch in epochs:
			with record_function('run_model_callbacks_begin_epoch') if data_args.do_profile else nullcontext():
				for callback in model_callbacks.get('begin_epoch', []):
					callback(epoch=epoch, batch=None)
			
			# pass through the training set
			n_observed_examples = 0
			epoch_train_losses = []
			each_train_losses = {}
			
			with record_function('run_train_epoch') if data_args.do_profile else nullcontext():
				for i, inputs in enumerate(dataloader['train']):
					with record_function('run_model_callbacks_pre_train_batch') if data_args.do_profile else nullcontext():
						for callback in model_callbacks.get('pre_train_batch', []):
							callback(epoch=epoch, batch=i)
					
					with record_function('setup_train_batch_metadata') if data_args.do_profile else nullcontext():
						n_examples_in_batch = inputs['input_ids'].shape[0]
						
						# use this as a unique input identifier
						input_nums = list(range(n_observed_examples, n_observed_examples + n_examples_in_batch))
						n_observed_examples += n_examples_in_batch
						
						input_texts = train_dataset.texts[(n_observed_examples - n_examples_in_batch):n_observed_examples]
						input_labels = train_dataset.labels[(n_observed_examples - n_examples_in_batch):n_observed_examples]
						batch_metadata = train_dataset.metadata[(n_observed_examples - n_examples_in_batch):n_observed_examples]
					
					if data_args.data_preprocessing_fn_strategy.get('train') == 'per_batch':
						with record_function('data_preprocessing_per_train_batch') if data_args.do_profile else nullcontext():
							inputs = data_args.data_preprocessing_fn.get('train', data_preprocessing.identity)(
								inputs=inputs,
								model=model,
								tokenizer=tokenizer,
								**data_args.data_preprocessing_fn_kwargs.get('train', {}),
							)
							
							if data_args.data_preprocessing_fn.get('train') in data_preprocessing.UPDATE_LABELS_FNS:
								# update the labels if needed. This is for span denoising objectives.
								input_labels = [tokenizer.decode(label[label != -100]) for label in input_labels]
							
							if 'expanded_length' in inputs:
								input_nums, input_texts, input_labels, batch_metadata = data_preprocessing._expand_rows(
									input_nums,
									input_texts,
									input_labels,
									batch_metadata,
									expanded_lengths=inputs['expanded_length'],
								)
								del inputs['expanded_length']
					
					with record_function('place_inputs_on_model_device_train') if data_args.do_profile else nullcontext():
						inputs = {k: v.to(model.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
					
					# for gpt-bert. this is recorded in the results so we know what
					# mode the model was using for the batch whose results we're recording
					if get_model_task(model_name_or_path=model.name_or_path) == 'LM+MLM':
						model_mode = 'decoder' if model.config.is_decoder else 'encoder'
					
					with record_function('run_train_step') if data_args.do_profile else nullcontext():
						model.train()
						optimizer.zero_grad(set_to_none=True) # this is supposed to be faster than .zero_grad()
						# don't want to run the loop here if we're not actually debugging
						if logger.level == logging.DEBUG:
							logger.debug(f'{epoch=}, batch={i}')
							for k, v in inputs.items():
								logger.debug(f'{k}.device={v.device}')
							
							for name, parameter in model.named_parameters():
								logger.debug(f'{name}.device={parameter.device}')
						
						outputs = model(**inputs)
						
						loss = compute_loss(
							outputs=outputs,
							labels=inputs['labels'],
							losses_to_compute=losses.get('train', [loss_classes.OutputsDefaultLoss()]),
							loss_reduction_fn=data_args.loss_reduction_fns.get('train', torch.sum),
						)
						loss /= data_args.gradient_accumulation_steps
						loss.backward()
						
						with record_function('run_model_callbacks_pre_train_step') if data_args.do_profile else nullcontext():
							for callback in model_callbacks.get('pre_train_step', []):
								callback(epoch=epoch, batch=i)
						
						if (
							(i + 1) % data_args.gradient_accumulation_steps == 0 or
							(i + 1) == len(dataloader['train'])
						):
							optimizer.step()
					
					with record_function('record_train_batch_metrics') if data_args.do_profile else nullcontext():
						model.eval()
						
						if trial is None:
							addl_kwargs = dict(
								dataset_name=re.sub(
									r'\.(txt|json)\.gz$',
									'',
									os.path.split(data_args.train_file)[-1]
								),
								seed=data_args.seed,
							)
							
							# add individual losses to kwargs for metrics here
							for k in outputs.losses:
								addl_kwargs[k] = outputs.losses[k].item()
							
							if get_model_task(model_name_or_path=model.name_or_path) == 'LM+MLM':
								addl_kwargs.update(dict(model_mode=model_mode))
							
							for fn in data_args.evaluation_fns.get('train', []):
								with record_function(f'record_train_batch_metrics_{fn.__name__}') if data_args.do_profile else nullcontext():
									data_args.evaluation_fns_collate_fns.get('train', list.extend)(
										metrics,
										fn(
											model=model,
											tokenizer=tokenizer,
											inputs=inputs,
											input_texts=input_texts,
											input_labels=input_labels,
											input_nums=input_nums,
											batch_outputs=outputs,
											batch_metadata=batch_metadata,
											epoch=epoch,
											batch_number=i,
											dataset_type='train',
											loss=loss.item(),
											**addl_kwargs,
											**data_args.evaluation_fns_kwargs.get('train', {}).get(fn.__name__, {})
										)
									)
					
					epoch_train_losses.append(outputs.loss.item())
					for k in outputs.losses:
						each_train_losses[k] = each_train_losses.get(k, [])
						each_train_losses[k].append(outputs.losses[k].item())
					
					with record_function('run_model_callbacks_post_train_batch') if data_args.do_profile else nullcontext():
						for callback in model_callbacks.get('post_train_batch', []):
							callback(epoch=epoch, batch=i)
			
			with record_function('run_model_callbacks_pre_validation') if data_args.do_profile else nullcontext():
				for callback in model_callbacks.get('pre_validation', {}):
					callback(epoch=epoch, batch=i)
			
			# pass through the validation set
			n_observed_examples = 0
			epoch_validation_losses = []
			each_validation_losses = {}
			
			with record_function('run_val_epoch') if data_args.do_profile else nullcontext():
				for i, inputs in enumerate(dataloader['validation']):
					with record_function('run_model_callbacks_pre_validation_batch') if data_args.do_profile else nullcontext():
						for callback in model_callbacks.get('pre_validation_batch', {}):
							callback(epoch=epoch, batch=i)
					
					with record_function('setup_val_batch_metadata') if data_args.do_profile else nullcontext():
						n_examples_in_batch = inputs['input_ids'].shape[0]
						
						# use this as a unique input identifier
						input_nums = list(range(n_observed_examples, n_observed_examples + n_examples_in_batch))
						n_observed_examples += n_examples_in_batch
						
						input_texts = validation_dataset.texts[(n_observed_examples - n_examples_in_batch):n_observed_examples]
						input_labels = validation_dataset.labels[(n_observed_examples - n_examples_in_batch):n_observed_examples]
						batch_metadata = validation_dataset.metadata[(n_observed_examples - n_examples_in_batch):n_observed_examples]
					
					if data_args.data_preprocessing_fn_strategy.get('validation') == 'per_batch':
						with record_function('data_preprocessing_per_val_batch') if data_args.do_profile else nullcontext():
							inputs = data_args.data_preprocessing_fn.get('validation', data_preprocessing.identity)(
								inputs=inputs,
								model=model,
								tokenizer=tokenizer,
								**data_args.data_preprocessing_fn_kwargs.get('validation', {}),
							)
							
							if data_args.data_preprocessing_fn.get('validation') in data_preprocessing.UPDATE_LABELS_FNS:
								# update the labels if needed. This is for span denoising objectives.
								input_labels = [tokenizer.decode(label[label != -100]) for label in input_labels]
							
							if 'expanded_length' in inputs:
								input_nums, input_texts, input_labels, batch_metadata = data_preprocessing._expand_rows(
									input_nums,
									input_texts,
									input_labels,
									batch_metadata,
									expanded_lengths=inputs['expanded_length'],
								)
								del inputs['expanded_length']
					
					with record_function('place_inputs_on_model_device_val') if data_args.do_profile else nullcontext():
						inputs = {k: v.to(model.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
					
					# for gpt-bert. this is recorded in the results so we know what
					# mode the model was using for the batch whose results we're recording
					if get_model_task(model_name_or_path=model.name_or_path) == 'LM+MLM':
						model_mode = 'decoder' if model.config.is_decoder else 'encoder'
					
					with record_function('run_val_batch') if data_args.do_profile else nullcontext():
						with torch.no_grad():
							outputs = model(**inputs)
						
						dev_loss = compute_loss(
							outputs=outputs,
							labels=inputs['labels'],
							losses_to_compute=losses.get('validation', [loss_classes.OutputsDefaultLoss()]),
							loss_reduction_fn=data_args.loss_reduction_fns.get('validation', torch.sum),
						)
					
					if trial is None:
						addl_kwargs = dict(
							dataset_name=re.sub(
								r'\.(txt|json)\.gz$', '', os.path.split(data_args.validation_file)[-1]
							),
							seed=data_args.seed,
						)
						
						# add individual losses to kwargs passed to metrics here
						for k in outputs.losses:
							addl_kwargs[k] = outputs.losses[k].item()
						
						if get_model_task(model_name_or_path=model.name_or_path) == 'LM+MLM':
							addl_kwargs.update(dict(model_mode=model_mode))
						
						for fn in data_args.evaluation_fns.get('validation', []):
							with record_function(f'record_val_batch_metrics_{fn.__name__}') if data_args.do_profile else nullcontext():
								data_args.evaluation_fns_collate_fns.get('validation', list.extend)(
									metrics,
									fn(
										model=model,
										tokenizer=tokenizer,
										inputs=inputs,
										input_texts=input_texts,
										input_labels=input_labels,
										input_nums=input_nums,
										batch_outputs=outputs,
										batch_metadata=batch_metadata,
										epoch=epoch,
										batch_number=i,
										dataset_type='validation',
										loss=dev_loss.item(),
										**addl_kwargs,
										**data_args.evaluation_fns_kwargs.get('validation', {}).get(fn.__name__, {})
									)
								)
					
					epoch_validation_losses.append(dev_loss.item())
					for k in outputs.losses:
						each_validation_losses[k] = each_validation_losses.get(k, [])
						each_validation_losses[k].append(outputs.losses[k].item())
					
					with record_function('run_model_callbacks_post_validation_batch') if data_args.do_profile else nullcontext():
						for callback in model_callbacks.get('post_validation_batch', []):
							callback(epoch=epoch, batch=i)
			
			# patience implementation
			if np.mean(epoch_validation_losses) < best_dev_loss - data_args.delta:
				best_dev_loss = np.mean(epoch_validation_losses)
				patience_counter = 0
				best_epoch = epoch + 1
				with record_function('store_best_model_state_dict') if data_args.do_profile else nullcontext():
					if data_args.move_tmp_state_dict_to_cpu:
						# we use deepcopy here just in case the model is already on the CPU
						best_model_state_dict = {k: deepcopy(v.cpu()) for k, v in model.state_dict().items()}
					else:
						best_model_state_dict = deepcopy(model.state_dict())
			else:
				patience_counter += 1
				patience_counter = min(data_args.patience, patience_counter)
			
			postfix = dict(
				train_loss=f'{np.mean(epoch_train_losses).item():.2f}',
				train_losses=str({k: float(f'{np.mean(v):.2f}') for k, v in each_train_losses.items()}), 
				dev_loss=f'{np.mean(epoch_validation_losses).item():.2f}', 
				dev_losses=str({k: float(f'{np.mean(v):.2f}') for k, v in each_validation_losses.items()}),
				pat=f'{data_args.patience - patience_counter}', 
			)
			
			epochs.set_postfix(**postfix)
			
			with record_function('run_model_callbacks_end_epoch') if data_args.do_profile else nullcontext():
				for callback in model_callbacks.get('end_epoch', []):
					callback(epoch=epoch, batch=None)
			
			# for trial pruning
			if trial is not None:
				trial.report(np.mean(epoch_validation_losses).item(), step=epoch)
				if trial.should_prune():
					raise optuna.TrialPruned()
			
			if patience_counter >= data_args.patience and epoch + 1 >= data_args.min_epochs:
				logger.info(
					f'Validation loss has not improved by {data_args.delta} in {patience_counter} epochs '
					f'(min_epochs={data_args.min_epochs}). Halting training at epoch {epoch}.'
				)
				break
	
	with record_function('run_model_callbacks_post_training') if data_args.do_profile else nullcontext():
		for callback in model_callbacks.get('post_training', []):
			callback(epoch=None, batch=None)
	
	if trial is None:
		if data_args.test_output_file_prefix is None:
			basename = re.sub(r'[\\/]', '-', model.name_or_path)
		else:
			basename = data_args.test_output_file_prefix
		
		for i, fn in enumerate(data_args.save_results_fns.get('train', [])):
			filename = data_args.save_results_fns_kwargs.get('train', {}).get(fn.__name__, {}).get('filename', None)
			if filename is None:
				filename = '{basename}-train_results-{i}.csv.gz'
			
			filename = filename.format(basename=basename, i=i)
			
			with record_function('save_train_results') if data_args.do_profile else nullcontext():
				fn(
					results=metrics, data_args=data_args, model=model,
					model_name=re.sub('["\']', '', model.config.name_or_path),
					filename=filename,
					**{
						k: v for k, v in data_args.save_results_fns_kwargs.get('train', {}).get(fn.__name__, {}).items()
						if k != 'filename'
					}
				)
		
		if data_args.save_best_model_state_to_disk:
			with record_function('save_best_model_state_to_disk') if data_args.do_profile else nullcontext():
				logger.info(f'Saving model state with lowest dev loss (epoch={best_epoch}) to disk')
				model.save_pretrained(
					save_directory=os.path.join(data_args.output_dir, 'model'), 
					state_dict=best_model_state_dict,
				)
				
				# save the tokenizer, too, in case we've modified it. Even if not, it's better than
				# guessing what the right tokenizer is.
				tokenizer.save_pretrained(
					save_directory=os.path.join(data_args.output_dir, 'tokenizer'),
				)
		
		# do this so that the model is in its best performing state
		# if we go on to use it later in the script
		with record_function('load_best_model_state') if data_args.do_profile else nullcontext():
			logger.info('Loading model state with lowest dev loss')
			model.load_state_dict(best_model_state_dict)
	
	# send back the lowest dev loss for optuna
	return best_dev_loss

def extract_surprisals(
	model: Union[AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForSeq2SeqLM],
	tokenizer: AutoTokenizer,
	dataset: Dataset,
	model_args: ModelArguments,
	data_args: DataTrainingArguments,
	**additional_metadata: dict,
) -> list[dict]:
	'''
	Evaluates a model on the test dataset.
	Saves results in data_args.output_dir as a csv.
	
	params:
		model (AutoModelForCausalLM)		: the model to evaluate.
		tokenizer (AutoTokenizer)			: the tokenizer for the model
		dataset (Dataset)					: the dataset to evaluate on
		metadata (list[dict])				: the metadata for each example
		input_texts (list[str])				: the dataset as input strings.
		model_args (ModelArguments)			: the ModelArguments.
		data_args (DataTrainingArguments)	: the arguments containing information about the data.
											  see the DataTrainingArguments class for more details.
		**additional_metadata				: additional metadata to add to each dictionary in the
											  output
	
	returns:
		list[dict]: a list of dictionaries containing surprisals for each token of each sentence
				    in the test dataset along with associated metadata.
	'''
	basename = re.sub(r'[\\/]', '-', model.name_or_path)
	dataloader = DataLoader(
		dataset.dataset,
		batch_size=data_args.per_device_test_batch_size,
		collate_fn=data_preprocessing.pad_batch,
	)
	_ = model.eval()
	
	if data_args.save_tmp_test_files:
		os.makedirs(data_args.output_dir, exist_ok=True)
	
	with record_function('setup_model_callbacks_eval') if data_args.do_profile else nullcontext():
		model_callbacks = {}
		for when_to_run_callbacks in ('pre_test_batch', 'post_test_batch'):
			model_callbacks[when_to_run_callbacks] = model_args.model_callbacks.get(when_to_run_callbacks, [])
			if model_callbacks[when_to_run_callbacks] and not isinstance(model_callbacks[when_to_run_callbacks], list):
				model_callbacks[when_to_run_callbacks] = [model_args.model_callbacks[when_to_run_callbacks]]
			
			if model_callbacks[when_to_run_callbacks]:
				model_callbacks[when_to_run_callbacks] = [
					callback(
						model=model, tokenizer=tokenizer,
						**model_args.model_callbacks_kwargs.get(when_to_run_callbacks, {}).get(callback.__name__, {})
					)
					for callback in model_callbacks[when_to_run_callbacks]
				]
	
	for dataset_type in data_args.evaluation_fns:
		if not isinstance(data_args.evaluation_fns[dataset_type], list):
			data_args.evaluation_fns[dataset_type] = [data_args.evaluation_fns[dataset_type]]
	
	n_observed_examples = 0
	metrics = data_args.results_container_fns.get('test', lambda: [])()
	
	for i, inputs in tqdm(enumerate(dataloader), total=len(dataloader)):
		with record_function('run_model_callbacks_pre_test_batch') if data_args.do_profile else nullcontext():
			for callback in model_callbacks.get('pre_test_batch', []):
				callback(epoch=None, batch=i)
		
		with record_function('setup_test_batch_metadata') if data_args.do_profile else nullcontext():
			n_examples_in_batch = inputs['input_ids'].shape[0]
			
			# use this as a unique input identifier
			input_nums = list(range(n_observed_examples, n_observed_examples + n_examples_in_batch))
			n_observed_examples += n_examples_in_batch
		
			if data_args.save_tmp_test_files:
				filename = data_args.save_tmp_test_files_filename.format(basename=basename, i=i)
				if os.path.isfile(os.path.join(data_args.output_dir, filename)):
					with record_function('load_tmp_test_file') if data_args.do_profile else nullcontext():
						data_args.evaluation_fns_collate_fns.get('test', list.extend)(
							metrics,
							data_args.load_tmp_test_files_fn(
								data_args=data_args,
								filename=filename
							)
						)
					
					continue
			
			input_texts = dataset.texts[(n_observed_examples - n_examples_in_batch):n_observed_examples]
			input_labels = dataset.labels[(n_observed_examples - n_examples_in_batch):n_observed_examples]
			batch_metadata = dataset.metadata[(n_observed_examples - n_examples_in_batch):n_observed_examples]
		
		if data_args.data_preprocessing_fn_strategy.get('test') == 'per_batch':
			with record_function('data_preprocessing_per_test_batch') if data_args.do_profile else nullcontext():
				inputs = data_args.data_preprocessing_fn.get('test', data_preprocessing.identity)(
					inputs=inputs,
					model=model,
					tokenizer=tokenizer,
					**data_args.data_preprocessing_fn_kwargs.get('test', {}),
				)
				
				if data_args.data_preprocessing_fn.get('test') in data_preprocessing.UPDATE_LABELS_FNS:
					# update the labels if needed. This is for span denoising objectives.
					input_labels = [tokenizer.decode(label[label != -100]) for label in input_labels]
				
				if 'expanded_length' in inputs:
					input_nums, input_texts, input_labels, batch_metadata = data_preprocessing._expand_rows(
						input_nums,
						input_texts,
						input_labels,
						batch_metadata,
						expanded_lengths=inputs['expanded_length'],
					)
					del inputs['expanded_length']
		
		with record_function('place_inputs_on_model_device_test') if data_args.do_profile else nullcontext():
			inputs = {k: v.to(model.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
		
		if get_model_task(model_name_or_path=model.name_or_path) == 'LM+MLM':
			model_mode = 'decoder' if model.config.is_decoder else 'encoder'
			addl_kwargs = dict(model_mode=model_mode)
		else:
			addl_kwargs = {}
		
		with record_function('run_test_batch') if data_args.do_profile else nullcontext():
			with torch.no_grad():
				batch_outputs = model(**inputs)
		
		for fn in data_args.evaluation_fns.get('test', []):
			with record_function(f'record_test_batch_metrics_{fn.__name__}') if data_args.do_profile else nullcontext():
				results = fn(
					model=model,
					tokenizer=tokenizer,
					inputs=inputs,
					input_texts=input_texts,
					input_labels=input_labels,
					input_nums=input_nums,
					batch_outputs=batch_outputs,
					batch_metadata=batch_metadata,
					dataset_type='test',
					**addl_kwargs,
					**additional_metadata,
					**data_args.evaluation_fns_kwargs.get('test', {}).get(fn.__name__, {}),
				)
			
			data_args.evaluation_fns_collate_fns.get('test', list.extend)(metrics, results)
		
		# TODO: this needs to be customizable
		if data_args.save_tmp_test_files:
			with record_function('save_tmp_test_files') if data_args.do_profile else nullcontext():
				filename = data_args.save_tmp_test_files_filename.format(basename=basename, i=i)
				data_args.save_tmp_test_files_fn(
					results=results,
					data_args=data_args,
					model=model,
					model_name=model.name_or_path,
					filename = filename,
				)
		
		with record_function('run_model_callbacks_post_test_batch') if data_args.do_profile else nullcontext():
			for callback in model_callbacks.get('post_test_batch', []):
				callback(epoch=None, batch=i)
	
	if data_args.save_tmp_test_files:
		for file in glob('tmpbatch*.json.gz'):
			os.remove(file)
	
	return metrics

def finetune_lm(
	model_args: ModelArguments,
	data_args: DataTrainingArguments,
	optim_args: OptimizationArguments,
	trial: Optional[optuna.trial.Trial] = None
) -> float:
	'''Main function.'''
	if data_args.log_debug:
		logger.setLevel(logging.DEBUG)
	
	if optim_args.do_optimize:
		optim_args.set_suggested_values(data_args=data_args, trial=trial)
	else:
		logger.info(f'Setting seed to {data_args.seed}.')
		set_seed(data_args.seed)
	
	if data_args.output_dir is None or '{now}' in data_args.output_dir:
		data_args._set_output_dir(model_name=model_args.model_name_or_path)
	
	logger.info(f'Model parameters: {model_args}')
	logger.info(f'Data parameters: {data_args}')
	
	with record_function('load_tokenizer_and_model') if data_args.do_profile else nullcontext():
		tokenizer, model = load_tokenizer_and_model(model_args)
	
	# if we don't provide a train file, this lets us just evaluate the model
	if data_args.train_file:
		with record_function('load_train_datasets') if data_args.do_profile else nullcontext():
			train_dataset = Dataset(
				file=data_args.train_file,
				model=model,
				tokenizer=tokenizer,
				split_name='train',
				max_samples=data_args.max_train_samples,
				max_length=data_args.max_length,
				preprocessing_num_workers=data_args.preprocessing_num_workers,
				overwrite_cache=data_args.overwrite_cache,
				data_preprocessing_fn=data_args.data_preprocessing_fn.get('train', data_preprocessing.identity),
				data_preprocessing_fn_kwargs=data_args.data_preprocessing_fn_kwargs.get('train', {}),
				data_preprocessing_fn_strategy=data_args.data_preprocessing_fn_strategy.get('train', 'once'),
			)
			
			validation_dataset = Dataset(
				file=data_args.validation_file,
				model=model,
				tokenizer=tokenizer,
				split_name='validation',
				max_samples=data_args.max_validation_samples,
				max_length=data_args.max_length,
				preprocessing_num_workers=data_args.preprocessing_num_workers,
				overwrite_cache=data_args.overwrite_cache,
				data_preprocessing_fn=data_args.data_preprocessing_fn.get('validation', data_preprocessing.identity),
				data_preprocessing_fn_kwargs=data_args.data_preprocessing_fn_kwargs.get('validation', {}),
				data_preprocessing_fn_strategy=data_args.data_preprocessing_fn_strategy.get('validation', 'once'),
			)
		
		with record_function('finetune_model') if data_args.do_profile else nullcontext():
			best_dev_loss = finetune_model(
				model=model,
				tokenizer=tokenizer,
				train_dataset=train_dataset,
				validation_dataset=validation_dataset,
				model_args=model_args,
				data_args=data_args,
				trial=trial,
			)
	
	# only run the test if we're not optimizing, since we shouldn't optimize
	# on the test datasets anyway
	if trial is None and data_args.test_file:
		# if we only have one dataset, put it in a list
		# so the loop below works
		if isinstance(data_args.test_file, str):
			data_args.test_file = [data_args.test_file]
		
		with record_function('setup_model_callbacks_test') if data_args.do_profile else nullcontext():
			model_callbacks = {}
			for when_to_run_callbacks in model_args.model_callbacks:
				model_callbacks[when_to_run_callbacks] = model_args.model_callbacks[when_to_run_callbacks]
				if model_callbacks[when_to_run_callbacks] and not isinstance(model_callbacks[when_to_run_callbacks], list):
					model_callbacks[when_to_run_callbacks] = [model_args.model_callbacks[when_to_run_callbacks]]
				
				if model_callbacks[when_to_run_callbacks]:
					model_callbacks[when_to_run_callbacks] = [
						callback(
							model=model, tokenizer=tokenizer,
							**model_args.model_callbacks_kwargs.get(when_to_run_callbacks, {}).get(callback.__name__, {})
						)
						for callback in model_callbacks[when_to_run_callbacks]
					]
		
		with record_function('run_model_callbacks_pre_test') if data_args.do_profile else nullcontext():
			for callback in model_callbacks.get('pre_test', []):
				callback(epoch=None, batch=None)
		
		test_results = data_args.results_container_fns.get('test', lambda: [])()
		logger.info('Beginning testing...')
		for test_file in data_args.test_file:
			with record_function('run_model_callbacks_pre_test_dataset') if data_args.do_profile else nullcontext():
				for callback in model_callbacks.get('pre_test_dataset', []):
					callback(epoch=None, batch=None)
			
			with record_function(f'load_test_dataset_{test_file}') if data_args.do_profile else nullcontext():
				test_dataset = Dataset(
					file=test_file,
					model=model,
					tokenizer=tokenizer,
					split_name='test',
					max_samples=data_args.max_test_samples,
					max_length=data_args.max_length,
					preprocessing_num_workers=data_args.preprocessing_num_workers,
					overwrite_cache=data_args.overwrite_cache,
					data_preprocessing_fn=data_args.data_preprocessing_fn.get('test', data_preprocessing.identity),
					data_preprocessing_fn_kwargs=data_args.data_preprocessing_fn_kwargs.get('test', {}),
					data_preprocessing_fn_strategy=data_args.data_preprocessing_fn_strategy.get('test', 'once'),
				)
			
			with record_function(f'run_test_{test_file}') if data_args.do_profile else nullcontext():
				data_args.evaluation_fns_collate_fns.get('test', list.extend)(
					test_results,
					extract_surprisals(
						model=model,
						tokenizer=tokenizer,
						dataset=test_dataset,
						model_args=model_args,
						data_args=data_args,
						**dict(
							dataset_name=re.sub(r'\.(txt|json)\.gz$', '', os.path.split(test_file)[-1])
						)
					)
				)
			
			with record_function('run_model_callbacks_post_test_dataset') if data_args.do_profile else nullcontext():
				for callback in model_callbacks.get('post_test_dataset', []):
					callback(epoch=None, batch=None)
		
		if data_args.test_output_file_prefix is None:
			basename = re.sub(r'[\\/]', '-', model.name_or_path)
		else:
			basename = data_args.test_output_file_prefix
		
		for i, fn in enumerate(data_args.save_results_fns.get('test', [])):
			filename = data_args.save_results_fns_kwargs.get('test', {}).get(fn.__name__, {}).get('filename', None)
			if filename is None:
				filename = '{basename}-test_results-{i}.csv.gz'
			
			filename = filename.format(basename=basename, i=i)
			
			with record_function(f'save_test_results_{fn.__name__}') if data_args.do_profile else nullcontext():
				fn(
					results=test_results, data_args=data_args, model=model,
					filename=filename,
					**{
						k: v for k, v in data_args.save_results_fns_kwargs.get('test', {}).get(fn.__name__, {}).items()
						if k != 'filename'
					}
				)
	
	logger.info('All tasks complete.')
	if data_args.train_file:
		return best_dev_loss

def profile_finetune_lm(
	model_args: ModelArguments, 
	data_args: DataTrainingArguments, 
	optim_args: OptimizationArguments,
) -> tuple[torch.profiler.Profiler,float]:
	'''
	Wraps finetune lm in a pytorch profiler for resource usage testing.
	'''
	logger.info('Running profiler. This may result in additional overhead.')
	with profile(**data_args.profile_kwargs) as prof:
		result = finetune_lm(model_args=model_args, data_args=data_args, optim_args=optim_args)
	
	logger.info('Saving profiler results...')
	if not 'path' in data_args.export_chrome_trace_kwargs:
		data_args.export_chrome_trace_kwargs['path'] = f'{data_args.output_dir}/profile_trace.json.gz'
	
	prof.export_chrome_trace(**data_args.export_chrome_trace_kwargs)
	breakpoint()
	with open(f'{data_args.output_dir}/profile_table.txt', 'wt') as out_file:
		out_file.write(prof.key_averages(**data_args.key_averages_kwargs).table(**data_args.table_kwargs))
	
	logger.info('Profiler study complete.')
	return prof, result

def optimize_finetune_lm(
	model_args: ModelArguments, 
	data_args: DataTrainingArguments, 
	optim_args: OptimizationArguments,
) -> optuna.study.Study:
	'''
	Wrapper function to optimize the results of finetune_lm.
	'''
	if data_args.log_debug:
		logger.setLevel(logging.DEBUG)
	
	def save_optimization_results(study: optuna.study.study.Study) -> None:
		'''
		Save results from optimization study.
		params: study: optuna.study.study.Study: the study whose results are to be saved
		'''
		df = study.trials_dataframe()
		
		# remove any blank rows (those for which state is still RUNNING seem
		# to correspond to what the study object reports before it's been concluded)
		df = df[df.state != 'RUNNING']
		df = df.assign(
			model_name=re.sub('["\']', '', model_args.model_name_or_path),
			task=get_model_task(model_args.model_name_or_path),
		)
		
		df.to_csv(os.path.join(data_args.output_dir, 'optimization_trials.csv.gz'), index=False)
		
		# save plots
		# find all the available visualization functions in optuna currently.
		# we'll try each of them and then only keep the ones that don't error
		# due to the current study structure.
		viz_functions = [(k, v) for k, v in vars(optuna.visualization).items() if isinstance(v, types.FunctionType)]
		# sort to keep the order consistent
		viz_functions = sorted(viz_functions, key=lambda t: t[0])
		viz_functions = [v for _, v in viz_functions]
		
		# if we don't do this, we get a ton of log messages we don't want
		logging.getLogger('kaleido').setLevel(logging.WARNING)
		logging.getLogger('choreographer').setLevel(logging.WARNING)
		
		# plotly can only save a single file to a pdf. So we'll save them in a
		# temporary directory, and then merge them into the output dir.
		with tempfile.TemporaryDirectory(dir=data_args.output_dir) as tempdir:
			for i, viz_function in enumerate(viz_functions):
				try:
					fig = viz_function(study)
					fig.write_image(os.path.join(tempdir, f'{i:0{len(str(len(viz_functions)))}d}.pdf'))
				except TypeError:
					# the first function isn't really a plotting function, so we catch the exception
					# it raises
					pass
				except ValueError:
					# one function sometimes doesn't work for the kind of studies we're running,
					# so catch the error it raises
					pass
			
			files = glob(os.path.join(tempdir, '*.pdf'))
			if files:
				with PdfMerger() as merger:
					for file in files:
						merger.append(file)
					
					# if we're running multiple processes, we don't want them stepping on each other's
					# toes here, so handle the potential file exists issue gracefully
					try:
						merger.write(os.path.join(data_args.output_dir, 'optimization_plots.pdf'))
					except Exception:
						pass
	
	if not optim_args.do_optimize:
		logger.warning(
			'`optimize_finetune_lm` was called, but `optim_args.do_optimize` was set to False. '
			'`finetune_lm` will be run instead.'
		)
		return finetune_lm(model_args=model_args, data_args=data_args, optim_args=optim_args)
	
	logger.info(f'Setting seed to {data_args.seed}.')
	set_seed(data_args.seed)
	logger.info(f'Optimization parameters: {optim_args.original_repr}')
	if data_args.output_dir is None:
		data_args._set_output_dir(model_name=model_args.model_name_or_path)
	
	os.makedirs(data_args.output_dir, exist_ok=True)
	
	trials = optim_args.study.get_trials(
		deepcopy=False,
		states=[optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED]
	)
	n_complete = len(trials)
	# if we're not limiting the max_trials or if we haven't reached that many trials yet,
	# run the study
	if optim_args.max_trials is None or n_complete < optim_args.max_trials:
		# add the callback if we've set the max trials
		# if we haven't, we'll just run the full number
		# of trials set
		if optim_args.max_trials is not None:
			optim_args.optimize_kwargs['callbacks'] = (
				optim_args.optimize_kwargs.get('callbacks', []) + 
				[optuna.study.MaxTrialsCallback(n_trials=optim_args.max_trials, states=None)]
			)
		
		optim_args.study.optimize(
			# we need to wrap finetune_lm in this function since optuna
			# doesn't support passing additional arguments to the optimized function,
			# and it will only pass the trial object as a positional argument in the
			# first slot. In general, we don't want to require using only kwargs in
			# in the `finetune_lm` function when we're not running a trial, so this is 
			# how we get around that
			lambda trial: finetune_lm(
				model_args=model_args, data_args=data_args, optim_args=optim_args, trial=trial
			),
			**optim_args.optimize_kwargs
		)
	
	logger.info(f'Best parameters: {optim_args.study.best_params}')
	logger.info(f'Best result: {optim_args.study.best_value}')
	save_optimization_results(study=optim_args.study)
	
	logger.info('Optimization study complete.')
	return optim_args.study

if __name__ == '__main__':
	model_args, data_args, optim_args = parse_args_into_dataclasses(
		ModelArguments, DataTrainingArguments, OptimizationArguments
	)
	if optim_args.do_optimize:
		_ = optimize_finetune_lm(model_args=model_args, data_args=data_args, optim_args=optim_args)
	elif data_args.do_profile:
		_ = profile_finetune_lm(model_args=model_args, data_args=data_args, optim_args=optim_args)
	else:
		_ = finetune_lm(model_args=model_args, data_args=data_args, optim_args=optim_args)
