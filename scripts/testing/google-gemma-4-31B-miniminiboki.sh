#!/bin/bash

#SBATCH --job-name=google-gemma-4-31B-miniminiboki
#SBATCH --output=joblogs/%x_%j.txt
#SBATCH --mem=250G
#SBATCH --partition=gpu_h200
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --mail-type=END,FAIL,INVALID_DEPEND

module load miniconda

source activate finetune-lm

echo "Running script scripts/testing/google-gemma-4-31B-miniminiboki.sh"
echo ""

python core/finetune_lm.py \
	--model_name_or_path "'google/gemma-4-31B'" \
	--model_kwargs.device_map balanced \
	--test_file "'data/miniminiboki_train/miniminiboki_train.txt.gz'" \
	--per_device_test_batch_size 100 \
	--evaluation_fns.test data_evaluation.save_logits \
	--evaluation_fns_collate_fns.test data_evaluation.noop \
	--results_container_fns.test data_evaluation.dict_wrapper \
	--save_results_fns.test data_evaluation.noop \
	--save_tmp_test_files \
	--save_tmp_test_files_fn data_evaluation.pickle \
	--save_tmp_test_files_filename "'{basename}-miniminiboki-batch-{i}.pkl.gz'" \
	--load_tmp_test_files_fn data_evaluation.noop \
	--output_dir "'outputs/kl_baseline_logits-miniminiboki/google-gemma-4-31B'"