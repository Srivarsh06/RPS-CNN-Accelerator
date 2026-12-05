# Build the MicroBlaze application with Vitis 2022.2 (xsct, no GUI):
#   xsct scripts/build_sw.tcl
# Needs vivado/mb_cnn_top.xsa from scripts/build_mb.tcl. Creates the workspace in
# sw/workspace (ignored by git); the ELF ends up in sw/workspace/rps_app/Release/rps_app.elf.
set root [file normalize [file join [file dirname [info script]] ..]]
set ws [file join $root sw workspace]
file delete -force $ws
file mkdir $ws
setws $ws
platform create -name rps_platform -hw [file join $root vivado mb_cnn_top.xsa] \
    -proc microblaze_0 -os standalone -out $ws
platform write
platform generate
app create -name rps_app -platform rps_platform -domain standalone_domain -template {Empty Application(C)} -lang c
importsources -name rps_app -path [file join $root sw rps_app src]
# Release build (-O2): the software baseline should be the best plain C can do
app config -name rps_app build-config release
app build -name rps_app
puts "ELF: [file join $ws rps_app Release rps_app.elf]"
