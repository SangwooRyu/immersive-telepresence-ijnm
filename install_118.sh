
# Check GPU and cuda version before install

conda create -n vv-profile python=3.10

conda activate vv-profile

# Pytorch
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118

# Pytorch3d
pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation

# diff-gaussian-rasterization
# pip install git+https://github.com/ashawkey/diff-gaussian-rasterization/ --no-build-isolation
pip install git+https://github.com/graphdeco-inria/diff-gaussian-rasterization/ --no-build-isolation

# simple-knn
pip install git+https://github.com/camenduru/simple-knn/ --no-build-isolation

# install dependencies
pip install -r requirements.txt --no-build-isolation
