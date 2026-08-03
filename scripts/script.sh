# Render
CUDA_VISIBLE_DEVICES=6 ~/phatdt/tools/blender-4.2.0-linux-x64/blender --background --python src/benchmark/renderer.py

# Crawl
CUDA_VISIBLE_DEVICES=6 python src/benchmark/crawler.py

# Anchor - Satellite
conda activate gim
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. python src/benchmark/anchor_satellite.py
conda deactivate

# Anchor - Drone
CUDA_VISIBLE_DEVICES=6 python src/benchmark/anchor_drone.py


# Drone - Satellite
CUDA_VISIBLE_DEVICES=6 python src/benchmark/drone_satellite.py

# Metric
CUDA_VISIBLE_DEVICES=6 python src/benchmark/metrics.py

# Class
CUDA_VISIBLE_DEVICES=6 python src/benchmark/classes.py