#!/usr/bin/env bash
# Run all standalone RTL tests, or pass testbench names to run a subset.
# Requires Verilator 5 and a C++20 compiler.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p obj_sim
cp mem/selftest_*.mem mem/milestone_2a/{images_int8,images_gray,*_weights,*_biases,requant_multipliers,requant_shifts}.mem \
   mem/milestone_2a/expected_{conv{1,2}_{acc,q,relu,pool},logits,prediction}.mem tb/fixtures/requant_vectors.mem obj_sim/
if (($# == 0)); then
  set -- tb_mac_engine tb_selftest_top tb_requantize tb_model_memories tb_activation_bram tb_inference_axi_lite tb_conv1_pool1 tb_two_layer_cnn tb_cnn_argmax tb_full_cnn tb_video_overlay tb_demo_control tb_cnn_upload_system
fi
for top in "$@"; do
  benches=("tb/$top.sv")
  if [[ $top == tb_full_cnn ]]; then
    benches+=(tb/tb_two_layer_cnn.sv)
  fi
  verilator --binary --timing -Wno-fatal -CFLAGS -std=c++20 --top-module "$top" \
    rtl/*.sv "${benches[@]}" -Mdir "obj_sim/$top" >/dev/null
  (cd obj_sim && "./$top/V$top")
done
