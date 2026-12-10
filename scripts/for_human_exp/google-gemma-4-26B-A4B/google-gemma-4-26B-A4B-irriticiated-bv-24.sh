#!/bin/bash

#SBATCH --job-name=google-gemma-4-26B-A4B-irriticiated-bv-24
#SBATCH --output=joblogs/%x_%j.txt
#SBATCH --mem-per-gpu=200G
#SBATCH --partition=gpu_b200
#SBATCH --gpus=3
#SBATCH --gpus-per-task=3
#SBATCH --gpus-per-node=3
#SBATCH --time=02:00:00
#SBATCH --mail-type=END,FAIL,INVALID_DEPEND

module load miniconda

source activate finetune-lm

echo "Running script scripts/for_human_exp/google-gemma-4-26B-A4B/google-gemma-4-26B-A4B-irriticiated-bv-24.sh"
echo ""

python core/finetune_lm.py \
	--model_name_or_path "'google/gemma-4-26B-A4B'" \
	--model_kwargs.device_map balanced \
	--train_file "'data/irriticiated_transitive_SVO-OSV_bv_for_human_exp/irriticiated_transitive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--validation_file "'data/irriticiated_passive_SVO-OSV_bv_for_human_exp/irriticiated_passive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--patience 30 \
	--epochs 1000 \
	--min_epochs 100 \
	--loss_classes.train loss_classes.OutputsDefaultLoss \
						 loss_classes.KLBaselineLoss \
	--loss_classes_kwargs.train.KLBaselineLoss.dataset "'data/miniboki_train/miniboki_train.txt.gz'" \
	--loss_classes_kwargs.train.KLBaselineLoss.model_kwargs.device_map balanced \
	--loss_classes_kwargs.train.KLBaselineLoss.scaleby 1.28 \
	--train_optimizer_kwargs.lr 1.87e-05 \
	--test_file "'data/syn_irriticiated_SVO-OSV_bv_for_human_exp/syn_irriticiated_SVO-OSV_bv_for_human_exp.txt.gz'" \
				"'data/combined_fillers_for_human_exp/combined_fillers_for_human_exp.txt.gz'" \
	--seed 24 \
	--save_best_model_state_to_disk False