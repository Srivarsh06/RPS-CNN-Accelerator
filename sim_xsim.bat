@echo off
setlocal
rem Run all standalone RTL tests with Vivado XSim. Set VIVADO to override the bin directory.
if not defined VIVADO set "VIVADO=C:\Xilinx\Vivado\2022.2\bin"
if not defined RPS_XSIM_BUILD set "RPS_XSIM_BUILD=obj_xsim"
pushd "%~dp0" || exit /b 1
if not exist "%RPS_XSIM_BUILD%" mkdir "%RPS_XSIM_BUILD%" || exit /b 1
cd "%RPS_XSIM_BUILD%" || exit /b 1
for %%F in (..\mem\selftest_*.mem ..\tb\fixtures\requant_vectors.mem) do (
    copy /y "%%F" . >nul || exit /b 1
)
for %%F in (images_int8 images_gray conv1_weights conv2_weights fc_weights conv1_biases conv2_biases fc_biases requant_multipliers requant_shifts expected_conv1_acc expected_conv1_q expected_conv1_relu expected_conv1_pool expected_conv2_acc expected_conv2_q expected_conv2_relu expected_conv2_pool) do (
    copy /y "..\mem\milestone_2a\%%F.mem" . >nul || exit /b 1
)
set "SOURCES="
for %%F in (..\rtl\*.sv ..\tb\tb_*.sv) do call :source "%%F"
call "%VIVADO%\xvlog.bat" -sv %SOURCES% || exit /b 1
for %%T in (tb_mac_engine tb_selftest_top tb_requantize tb_model_memories tb_activation_bram tb_inference_axi_lite tb_conv1_pool1 tb_two_layer_cnn) do (
    if exist %%T.log del %%T.log
    call "%VIVADO%\xelab.bat" %%T -s %%T_snapshot || exit /b 1
    call "%VIVADO%\xsim.bat" %%T_snapshot -R -log %%T.log || exit /b 1
    findstr /b /c:"PASS:" %%T.log >nul || exit /b 1
)
popd
exit /b 0

:source
set SOURCES=%SOURCES% %1
exit /b 0
