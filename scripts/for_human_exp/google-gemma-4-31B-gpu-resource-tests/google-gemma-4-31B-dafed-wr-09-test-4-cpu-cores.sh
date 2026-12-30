#!/bin/bash

#SBATCH --job-name=google-gemma-4-31B-dafed-wr-09-test-4-cpu-cores
#SBATCH --output=joblogs/%x_%j.txt
#SBATCH --mem=300G
#SBATCH --partition=gpu_b200
#SBATCH --gpus=4
#SBATCH --gpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --mail-type=END,FAIL,INVALID_DEPEND

module load miniconda

source activate finetune-lm

echo "Running script scripts/for_human_exp/google-gemma-4-31B-gpu-resource-tests/google-gemma-4-31B-dafed-wr-09-test-4-cpu-cores.sh"
echo ""

python core/finetune_lm.py \
	--model_name_or_path "'google/gemma-4-31B'" \
	--output_dir "'outputs/gpu-resource-tests/google-gemma-4-31B-test-4-cpu-cores/{now}'" \
	--model_kwargs.device_map balanced \
	--train_file "'data/dafed_transitive_SVO-OSV_wr_for_human_exp/dafed_transitive_SVO-OSV_wr_for_human_exp.txt.gz'" \
	--validation_file "'data/dafed_passive_SVO-OSV_wr_for_human_exp/dafed_passive_SVO-OSV_wr_for_human_exp.txt.gz'" \
	--patience 30 \
	--epochs 1000 \
	--min_epochs 100 \
	--loss_classes.train loss_classes.OutputsDefaultLoss \
						 loss_classes.KLBaselineLoss \
	--loss_classes_kwargs.train.KLBaselineLoss.dataset "'data/miniboki_train/miniboki_train.txt.gz'" \
	--loss_classes_kwargs.train.KLBaselineLoss.model_kwargs.device_map balanced \
	--loss_classes_kwargs.train.KLBaselineLoss.scaleby 2.69 \
	--train_optimizer_kwargs.lr 2.03e-05 \
	--test_file "'data/syn_dafed_SVO-OSV_wr_for_human_exp/syn_dafed_SVO-OSV_wr_for_human_exp.txt.gz'" \
				"'data/combined_fillers_for_human_exp/combined_fillers_for_human_exp.txt.gz'" \
	--seed 9 \
	--save_best_model_state_to_disk False
