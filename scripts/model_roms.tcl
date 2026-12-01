# Deployment ROMs only. Keep expected_* and the Python vector fixture in simulation.
proc model_rom_files {root} {
    set result {}
    foreach name {
        images_int8 images_gray conv1_weights conv2_weights fc_weights
        conv1_biases conv2_biases fc_biases requant_multipliers requant_shifts
    } {
        lappend result [file join $root mem milestone_2a ${name}.mem]
    }
    return $result
}
