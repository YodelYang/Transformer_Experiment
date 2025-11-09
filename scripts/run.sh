#!/bin/bash

echo "正在激活conda环境：llm"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null
conda activate llm

find_free_gpu() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
        --format=csv,noheader,nounits | \
    awk -F', ' '{
        gsub(/[^0-9]/,"",$2);
        gsub(/[^0-9]/,"",$3);
        if ($2 < 100 && $3 == 0) {
            print $1;
            exit 0;
        }
    }'
}

echo "正在检查GPU状态..."
FREE_GPU=$(find_free_gpu)

if [ -z "$FREE_GPU" ]; then
    echo "错误：未找到完全空闲的GPU（利用率0%且显存<100MB）"
    echo "当前GPU状态："
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits
    echo ""
    echo "提示：GPU 2 的显存使用为14MB，但可能因为解析问题未被识别"
    exit 1
fi

echo "找到空闲GPU：$FREE_GPU，开始运行程序..."

CUDA_VISIBLE_DEVICES="$FREE_GPU" python src/train.py --seed 42