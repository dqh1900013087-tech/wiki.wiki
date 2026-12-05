```bash
#!/usr/bin/env bash
set -e

MODEL_PATH=${MODEL_PATH:-/models/DeepSeek-V4-Flash-0731}
SGLANG_ROOT=${SGLANG_ROOT:-/sgl-workspace/sglang}
LOG_DIR=${LOG_DIR:-"$PWD/logs/dsv4-8card-l3"}

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

unset PYTHONHOME RANK_TABLE_FILE HCCL_IF_IP HCCL_SOCKET_FAMILY ASCEND_MF_STORE_URL ASCEND_LAUNCH_BLOCKING
unset SGLANG_HICACHE_MEMCACHE_CONFIG_PATH
export PYTHONPATH="$SGLANG_ROOT/python":\
/usr/local/Ascend/cann-9.2.0/python/site-packages:\
/usr/local/Ascend/cann-9.2.0/opp/built-in/op_impl/ai_core/tbe:\
/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:\
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=/usr/local/python3.12.15/lib/python3.12/site-packages/memfabric_hybrid/lib:\
/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/examples:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/tests/atbopstest:\
/usr/local/Ascend/cann-9.2.0/lib64:/usr/local/Ascend/cann-9.2.0/lib64/plugin/opskernel:/usr/local/Ascend/cann-9.2.0/lib64/plugin/nnengine:/usr/local/Ascend/cann-9.2.0/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:\
/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/lib:\
/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64:/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64/plugin:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/opskernel:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/nnengine:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling:/usr/local/python3.12.15/lib
export ASCEND_CUSTOM_OPP_PATH=/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/_cann/vendors/sgl_kernel_npu:\
/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/_cann/vendors/vendor_sgl_cann_recipes_infer:\
/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/_cann/vendors/vendor_sgl_ops_transformer_dsv4_transformer:\
/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/_cann/vendors/vendor_sgl_ops_transformer_experimental_transformer
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ASCEND_USE_FIA=1 HCCL_INTRA_DMA_ENABLE=1
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=2048
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32 SGLANG_SET_CPU_AFFINITY=1
export MF_PROTOCOL=device_urma MF_STORE_PROTOCOL=device_urma MF_TRANSFER_TIMEOUT=10000 MF_HYBM_URMA_SWAP_SPACE_SIZE=512
export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0 MC_USE_TENT=1 MOONCAKE_MASTER=127.0.0.1:50193
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export MC_TENT_CONF="$LOG_DIR/tent.json"
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False SGLANG_OPT_FUSE_WQA_WKV=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128 DEEPEP_HCCL_BUFFSIZE=2600
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=8192 DEEPEP_NORMAL_LONG_SEQ_ROUND=8
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
export SGLANG_HUGEPAGE_SIZE=2MB
mkdir -p "$LOG_DIR"
cat >"$LOG_DIR/tent.json" <<'JSON'
{"metadata_type":"p2p","rpc_server_hostname":"127.0.0.1","rpc_server_port":0,"log_level":"info","transports":{"memfabric":{"enable":true}},"policy":[{"name":"memfabric_memory","segment_type":"memory","transports":["memfabric"]}]}
JSON

trap 'jobs -pr | xargs -r kill' EXIT
/usr/local/python3.12.15/bin/mooncake_master --rpc_address=127.0.0.1 --rpc_port=50193 \
  --metrics_host=127.0.0.1 --metrics_port=19193 --eviction_high_watermark_ratio=0.95 \
  >"$LOG_DIR/master.log" 2>&1 &
sleep 2

/usr/local/python3.12.15/bin/python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --page-size 128 --tp-size 8 --pp-size 1 --dp-size 1 --attn-dp-size 4 \
  --trust-remote-code --device npu --attention-backend dsv4 --watchdog-timeout 9000 \
  --mem-fraction-static 0.62 --prefill-max-requests 256 --max-prefill-tokens 70000 \
  --max-running-requests 256 --chunked-prefill-size 131072 --tokenizer-worker-num 16 \
  --ep-size 8 --moe-a2a-backend deepep --deepep-mode auto --enable-dp-lm-head \
  --kv-cache-dtype bfloat16 --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --load-balance-method round_robin --max-total-tokens 140000 \
  --enable-hierarchical-cache --hicache-ratio 0.5 --hicache-io-backend kernel_ascend \
  --hicache-mem-layout page_first --hicache-host-memory-mode cache --hicache-write-policy write_through \
  --hicache-storage-prefetch-policy wait_complete --hicache-storage-backend mooncake \
  --hicache-storage-backend-extra-config '{"master_server_address":"127.0.0.1:50193","master_metrics_port":19193,"metadata_server":"P2PHANDSHAKE","protocol":"tcp","global_segment_size":"8gb","local_hostname":"127.0.0.1","extra_backend_tag":"single-dsv4-0731-a5"}' \
  --enable-cache-report --nnodes 1 --node-rank 0 --dist-init-addr 127.0.0.1:51183 \
  --host 127.0.0.1 --port 18193 --reasoning-parser deepseek-v4 \
  >"$LOG_DIR/server.log" 2>&1
```