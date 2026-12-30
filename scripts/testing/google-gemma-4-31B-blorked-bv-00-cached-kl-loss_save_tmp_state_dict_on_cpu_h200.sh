#!/bin/bash

#SBATCH --job-name=google-gemma-4-31B-blorked-bv-00-cached-kl-loss-save-tmp-state-dict-on-cpu_h200
#SBATCH --output=joblogs/%x_%j.txt
#SBATCH --mem=400G
#SBATCH --partition=gpu_h200
#SBATCH --gpus=2
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --mail-type=END,FAIL,INVALID_DEPEND

module load miniconda

source activate finetune-lm

echo "Running script scripts/for_human_exp/google-gemma-4-31B/google-gemma-4-31B-blorked-bv-00-cached-kl-loss_save_tmp_state_dict_on_cpu_h200.sh"
echo ""

python core/finetune_lm.py \
	--model_name_or_path "'google/gemma-4-31B'" \
	--model_kwargs.device_map balanced \
	--move_tmp_state_dict_to_cpu \
	--train_file "'data/blorked_transitive_SVO-OSV_bv_for_human_exp/blorked_transitive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--validation_file "'data/blorked_passive_SVO-OSV_bv_for_human_exp/blorked_passive_SVO-OSV_bv_for_human_exp.txt.gz'" \
	--patience 30 \
	--epochs 1000 \
	--min_epochs 100 \
	--loss_classes.train loss_classes.OutputsDefaultLoss \
						 loss_classes.CachedKLBaselineLoss \
	--loss_classes_kwargs.train.CachedKLBaselineLoss.dataset "'data/miniminiboki_train/miniminiboki_train.txt.gz'" \
	--loss_classes_kwargs.train.CachedKLBaselineLoss.scaleby 2.69 \
	--loss_classes_kwargs.train.CachedKLBaselineLoss.cached_logits_directory "'outputs/kl_baseline_logits-miniminiboki/google-gemma-4-31B'" \
	--train_optimizer_kwargs.lr 2.03e-05 \
	--test_file "'data/syn_blorked_SVO-OSV_bv_for_human_exp/syn_blorked_SVO-OSV_bv_for_human_exp.txt.gz'" \
				"'data/combined_fillers_for_human_exp/combined_fillers_for_human_exp.txt.gz'" \
	--seed 0 \
	--save_best_model_state_to_disk False
