#!/bin/bash

#SBATCH --job-name=gpt2-blorked-bv-00-no-kl-loss
#SBATCH --output=joblogs/%x_%j.txt
#SBATCH --mem=16G
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02-00:00:00
#SBATCH --mail-type=END,FAIL,INVALID_DEPEND

module load miniconda

source activate finetune-lm

echo "Running script scripts/for_human_exp/gpt2/gpt2-blorked-bv-00-no-kl-loss.sh"
echo ""

python core/finetune_lm.py \
	--model_name_or_path gpt2 \
	--model_kwargs.device_map balanced \
	--move_tmp_state_dict_to_cpu \
	--train_file "'data/blorked_transitive_SVO-OSV_bv_for_human_exp/blorked_transitive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--validation_file "'data/blorked_passive_SVO-OSV_bv_for_human_exp/blorked_passive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--patience 30 \
	--epochs 2 \
	--loss_classes.train loss_classes.OutputsDefaultLoss \
	--train_optimizer_kwargs.lr 1e-04 \
	--test_file "'data/syn_blorked_SVO-OSV_bv_for_human_exp/syn_blorked_SVO-OSV_bv_for_human_exp.txt.gz'" \
				"'data/combined_fillers_for_human_exp/combined_fillers_for_human_exp.txt.gz'" \
	--seed 0 \
	--save_best_model_state_to_disk False