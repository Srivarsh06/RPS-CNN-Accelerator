# MicroBlaze block design for mb_cnn_top (sourced by create_vivado_project.tcl).
#
# MicroBlaze with 128 KB local memory, debug module, AXI UARTLite (115200 8N1),
# AXI timer, and a 24-bit output GPIO for the HDMI game display. The CNN peripheral
# (cnn_upload_system) lives in SystemVerilog in the top level; the block design exports
# an AXI4-Lite master port (cnn_axi, 0x44A0_0000, 4 KB) and its reset to reach it.
#
# Address map:
#   0x0000_0000  128 KB  local memory (code, data, model weights)
#   0x4060_0000   64 KB  axi_uartlite_0
#   0x41C0_0000   64 KB  axi_timer_0
#   0x4000_0000   64 KB  game_gpio
#   0x44A0_0000    4 KB  cnn_axi (cnn_upload_system)

create_bd_design mb_block

# External ports: 100 MHz clock and lock from the top-level clk_wiz, board reset
set clk [create_bd_port -dir I -type clk -freq_hz 100000000 clk_100MHz]
set rst [create_bd_port -dir I -type rst reset_rtl_0]
set_property CONFIG.POLARITY ACTIVE_HIGH $rst
create_bd_port -dir I locked
create_bd_port -dir O -from 0 -to 0 -type rst cnn_aresetn

create_bd_cell -type ip -vlnv xilinx.com:ip:microblaze:11.0 microblaze_0
apply_bd_automation -rule xilinx.com:bd_rule:microblaze -config {
    axi_intc 0 axi_periph Enabled cache None clk /clk_100MHz debug_module {Debug Only}
    ecc None local_mem 128KB preset None } [get_bd_cells microblaze_0]
# Hardware multiplier and barrel shifter (used by the software CNN baseline)
set_property -dict [list CONFIG.C_USE_BARREL 1 CONFIG.C_USE_HW_MUL 1 CONFIG.C_USE_PCMP_INSTR 1] \
    [get_bd_cells microblaze_0]

# Reset: board button (active high) and clk_wiz lock
connect_bd_net [get_bd_ports reset_rtl_0] [get_bd_pins rst_clk_100MHz_100M/ext_reset_in]
connect_bd_net [get_bd_ports locked] [get_bd_pins rst_clk_100MHz_100M/dcm_locked]
connect_bd_net [get_bd_ports cnn_aresetn] [get_bd_pins rst_clk_100MHz_100M/peripheral_aresetn]

create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite:2.0 axi_uartlite_0
set_property -dict [list CONFIG.C_BAUDRATE 115200] [get_bd_cells axi_uartlite_0]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_timer:2.0 axi_timer_0
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 game_gpio
set_property -dict [list CONFIG.C_GPIO_WIDTH 24 CONFIG.C_ALL_OUTPUTS 1] [get_bd_cells game_gpio]

foreach slave {axi_uartlite_0 axi_timer_0 game_gpio} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
        Clk_master /clk_100MHz Clk_slave /clk_100MHz Clk_xbar /clk_100MHz \
        Master {/microblaze_0 (Periph)} Slave /$slave/S_AXI intc_ip Auto \
        master_apm 0] [get_bd_intf_pins $slave/S_AXI]
}

make_bd_intf_pins_external [get_bd_intf_pins axi_uartlite_0/UART]
set_property name uart_rtl_0 [get_bd_intf_ports UART_0]
make_bd_intf_pins_external [get_bd_intf_pins game_gpio/GPIO]
set_property name game [get_bd_intf_ports GPIO_0]

# Exported AXI4-Lite master for the CNN peripheral
set cnn [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 cnn_axi]
set_property -dict [list CONFIG.PROTOCOL AXI4LITE CONFIG.ADDR_WIDTH 32 CONFIG.DATA_WIDTH 32 \
    CONFIG.FREQ_HZ 100000000 CONFIG.HAS_BURST 0 CONFIG.HAS_CACHE 0 CONFIG.HAS_LOCK 0 \
    CONFIG.HAS_QOS 0 CONFIG.HAS_REGION 0] $cnn
set_property CONFIG.ASSOCIATED_BUSIF cnn_axi $clk
set periph [get_bd_cells microblaze_0_axi_periph]
set n [get_property CONFIG.NUM_MI $periph]
set_property CONFIG.NUM_MI [expr {$n + 1}] $periph
set mi [format M%02d $n]
connect_bd_intf_net [get_bd_intf_pins $periph/${mi}_AXI] $cnn
connect_bd_net [get_bd_ports clk_100MHz] [get_bd_pins $periph/${mi}_ACLK]
connect_bd_net [get_bd_pins rst_clk_100MHz_100M/peripheral_aresetn] [get_bd_pins $periph/${mi}_ARESETN]

assign_bd_address -target_address_space /microblaze_0/Data [get_bd_addr_segs cnn_axi/Reg] -force
set_property offset 0x44A00000 [get_bd_addr_segs microblaze_0/Data/SEG_cnn_axi_Reg]
set_property range 4K [get_bd_addr_segs microblaze_0/Data/SEG_cnn_axi_Reg]
foreach {seg base} {axi_uartlite_0 0x40600000 axi_timer_0 0x41C00000 game_gpio 0x40000000} {
    set s [get_bd_addr_segs -of_objects [get_bd_addr_spaces microblaze_0/Data] -filter "NAME =~ *${seg}*"]
    set_property offset $base $s
}

validate_bd_design
save_bd_design
