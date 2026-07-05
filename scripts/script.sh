# Render no logs
CUDA_VISIBLE_DEVICES=6 ~/phatdt/tools/blender-4.2.0-linux-x64/blender --background --python src/benchmark/renderer.py 2> /dev/null

# Render
CUDA_VISIBLE_DEVICES=6 ~/phatdt/tools/blender-4.2.0-linux-x64/blender --background --python src/benchmark/renderer.py

# Crawl
CUDA_VISIBLE_DEVICES=6 python src/benchmark/crawler.py

# Drone - Anchor
CUDA_VISIBLE_DEVICES=6 python src/benchmark/drone_anchor.py

# Anchor - Satellite
CUDA_VISIBLE_DEVICES=6 python src/benchmark/anchor_satellite.py

# Drone - Satellite
CUDA_VISIBLE_DEVICES=6 python src/benchmark/drone_satellite.py

# Metric
CUDA_VISIBLE_DEVICES=6 python src/benchmark/metrics.py

# Class
CUDA_VISIBLE_DEVICES=6 python src/benchmark/classes.py