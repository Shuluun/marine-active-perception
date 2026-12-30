from pathlib import Path
import subprocess,hashlib
P=Path.cwd()/"cache"
url='https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/'
sha='ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
model=P/'model.safetensors'
