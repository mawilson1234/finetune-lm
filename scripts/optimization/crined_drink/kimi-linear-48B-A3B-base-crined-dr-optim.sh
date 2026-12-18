#!/bin/bash

#SBATCH --job-name=Kimi-Linear-48B-A3B-Base-crined-dr-optim
#SBATCH --output=joblogs/%x_%j.txt
#SBATCH --mem-per-gpu=132G
#SBATCH --partition=gpu_b200
#SBATCH --gpus=6
#SBATCH --gpus-per-task=6
#SBATCH --gpus-per-node=6
#SBATCH --time=02-00:00:00
#SBATCH --mail-type=END,FAIL,INVALID_DEPEND

module load miniconda

source activate finetune-lm

echo "Running script scripts/crined_drink/Kimi-Linear-48B-A3B-Base-crined-dr-optim.sh"
echo ""

python core/finetune_lm.py \
	--model_name_or_path "'moonshotai/Kimi-Linear-48B-A3B-Base'" \
	--model_kwargs.device_map balanced \
	--train_file "'data/crined_transitive_SVO-OSV_dr_for_human_exp/crined_transitive_SVO-OSV_dr_for_human_exp.txt.gz'" \
	--validation_file "'data/crined_passive_SVO-OSV_dr_for_human_exp/crined_passive_SVO-OSV_dr_for_human_exp.txt.gz'" \
	--patience 30 \
	--epochs 1000 \
	--min_epochs 100 \
	--loss_classes.train loss_classes.OutputsDefaultLoss \
						 loss_classes.KLBaselineLoss \
	--loss_classes_kwargs.train.KLBaselineLoss.dataset "'data/miniboki_train/miniboki_train.txt.gz'" \
	--loss_classes_kwargs.train.KLBaselineLoss.model_kwargs.device_map balanced \
	--do_optimize \
	--max_trials 100 \
	--optimize_kwargs.n_trials 100 \
	--study_kwargs.sampler optuna.samplers.TPESampler \
	--study_kwargs.sampler_kwargs __delete_field__ \
	--study_kwargs.pruner_kwargs.wrapped_pruner_kwargs.n_startup_steps 0 \
	--params.lr.values 1e-9 1e-3 \
	--params.lr.suggest_kwargs.log \
	--params.train_KLBaselineLoss_scaleby.values 1 5000 \
	--params.train_KLBaselineLoss_scaleby.type float \
	--params.train_KLBaselineLoss_scaleby.suggest_kwargs.log \
	--study_kwargs.storage optuna.storages.JournalStorage \
	--study_kwargs.storage_kwargs.log_storage optuna.storages.journal.JournalFileBackend \
	--study_kwargs.storage_kwargs.log_storage_kwargs.file_path "'./outputs/crined_transitive_SVO-OSV_dr_for_human_exp/moonshotai-Kimi-Linear-48B-A3B-Base/optuna_journal_storage.log'" \
	--study_kwargs.storage_kwargs.log_storage_kwargs.lock_obj optuna.storages.journal.JournalFileOpenLock \
	--study_kwargs.storage_kwargs.log_storage_kwargs.lock_obj_kwargs.filepath "'./outputs/crined_transitive_SVO-OSV_dr_for_human_exp/moonshotai-Kimi-Linear-48B-A3B-Base-optuna_journal_storage.log'" \
	--study_kwargs.load_if_exists
