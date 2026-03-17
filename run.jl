using CUDA

const FEW_FREQUENCIES = (1005, 1110, 1200, 1305, 1410)
const MANY_FREQUENCIES=(1005, 1020, 1035, 1050, 1065, 1080, 1095, 1110, 1125, 1140, 1155, 1170, 1185, 1200, 1215, 1230, 1245, 1260, 1275, 1290, 1305, 1320, 1335, 1350, 1365, 1380, 1395, 1410)

const POWER_CAPS=(150, 175, 200, 225, 250, 275, 300)

function reset_gpus()
    run(`sudo nvidia-smi --power-limit=$(maximum(POWER_CAPS))`)
    run(`sudo nvidia-smi --reset-gpu-clocks`)
end

reset_gpus()

try
    for frequency in FEW_FREQUENCIES
        for power in POWER_CAPS
            run(`sudo nvidia-smi --lock-gpu-clocks=$(frequency),$(frequency)`)
            run(`sudo nvidia-smi --power-limit=$(power)`)

            dev = first(CUDA.NVML.devices())
            io = IOBuffer()

            energy_start = CUDA.NVML.energy_consumption(dev)
            start = time()
            run(pipeline(`build/cuda-stream --triad-only --numtimes 10000 --arraysize 150994944`; stdout=io, stderr=io))
            elapsed = time() - start
            energy_end = CUDA.NVML.energy_consumption(dev)

            str = String(take!(io))
            bandwidth = match(r"Bandwidth \(GB/s\): +([\d.]+)", str)[1]
            # Convert energy usage from Joule to Watt-Hour
            energy_wh = (energy_end - energy_start) / 3600
            json = """
            {
              "energy": $(energy_wh),
              "time": $(elapsed),
              "bandwidth": $(bandwidth)
            }
            """
            write("energy-time-$(frequency)-$(power).json", json)
        end
    end
finally
    reset_gpus()
end
