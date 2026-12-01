#!/usr/bin/env bash
# Run all standalone RTL tests with Verilator 5 and a C++20 compiler.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p obj_sim
cp mem/selftest_*.mem mem/milestone_2a/{images_int8,images_gray,*_weights,*_biases,requant_multipliers,requant_shifts}.mem \
   mem/milestone_2a/expected_conv{1,2}_{acc,q,relu,pool}.mem tb/fixtures/requant_vectors.mem obj_sim/
for top in tb_mac_engine tb_selftest_top tb_requantize tb_model_memories tb_activation_bram tb_inference_axi_lite tb_conv1_pool1 tb_two_layer_cnn; do
  verilator --binary --timing -Wno-fatal -CFLAGS -std=c++20 --top-module "$top" \
    rtl/*.sv "tb/$top.sv" -Mdir "obj_sim/$top" >/dev/null
  (cd obj_sim && "./$top/V$top")
done
