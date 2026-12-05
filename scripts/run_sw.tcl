# Program the bitstream and start the MicroBlaze application over JTAG:
#   xsct scripts/run_sw.tcl
set root [file normalize [file join [file dirname [info script]] ..]]
set bit [file join $root vivado rps_cnn.runs impl_1 mb_cnn_top.bit]
set elf [file join $root sw workspace rps_app Release rps_app.elf]
connect
targets -set -nocase -filter {name =~ "xc7s50*"}
fpga -file $bit
after 1000
targets -set -nocase -filter {name =~ "*microblaze*#0*"}
rst -processor
dow $elf
con
puts "running $elf"
disconnect
