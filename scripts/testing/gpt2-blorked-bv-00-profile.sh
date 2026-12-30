#!/bin/bash

#SBATCH --job-name=gpt2-blorked-bv-00-profile
#SBATCH --output=joblogs/%x_%j.txt
#SBATCH --mem=16G
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --mail-type=END,FAIL,INVALID_DEPEND

module load miniconda

source activate finetune-lm

echo "Running script scripts/for_human_exp/gpt2/gpt2-blorked-bv-00-profile.sh"
echo ""

python core/finetune_lm.py \
	--model_name_or_path gpt2 \
	--model_kwargs.device_map balanced \
	--train_file "'data/blorked_transitive_SVO-OSV_bv_for_human_exp/blorked_transitive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--validation_file "'data/blorked_passive_SVO-OSV_bv_for_human_exp/blorked_passive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--do_profile \
	--profile_kwargs.profile_memory \
	--profile_kwargs.with_stack \
	--patience 3 \
	--epochs 3 \
	--min_epochs 3 \
	--loss_classes.train loss_classes.OutputsDefaultLoss \
						 loss_classes.KLBaselineLoss \
	--loss_classes_kwargs.train.KLBaselineLoss.dataset "'data/miniboki_train/miniboki_train.txt.gz'" \
	--loss_classes_kwargs.train.KLBaselineLoss.scaleby 8 \
	--train_optimizer_kwargs.lr 1e-04 \
	--test_file "'data/syn_blorked_SVO-OSV_bv_for_human_exp/syn_blorked_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--seed 0 \
	--save_best_model_state_to_disk False \
	--output_dir "'outputs/profile/blorked_transitive_SVO-OSV_bv_for_human_exp/gpt2/{now}'"