To ease the process of installing all the dependencies, we provide a Dockerfile and a simple guideline to build a Docker image with all of above installed. The Docker image is built on top of Ubuntu 20.04, and it contains all the dependencies required to run the experiments. Dockerfiles are provided for NVIDIA GPUs (`Dockerfile.cu*`), AMD GPUs (`Dockerfile.rocm`), and Intel XPU GPUs (`Dockerfile.xpu`).

```bash
git clone --recursive https://github.com/tile-ai/tilelang TileLang
cd TileLang/docker
# build the image, this may take a while (around 10+ minutes on our test machine)
# replace the version number cu124 with the one you want to use
# replace .cu** with .rocm for AMD GPU
docker build -t tilelang_workspace -f Dockerfile.cu124 .
# run the container
# if it's nvidia
docker run -it --cap-add=SYS_ADMIN --network=host --gpus all --cap-add=SYS_PTRACE --shm-size=4G --security-opt seccomp=unconfined --security-opt apparmor=unconfined --name tilelang_test tilelang_workspace bash
# if it's amd
docker run -it --cap-add=SYS_ADMIN --network=host --device=/dev/kfd --device=/dev/dri  --cap-add=SYS_PTRACE --shm-size=4G --security-opt seccomp=unconfined --security-opt apparmor=unconfined --name tilelang_test tilelang_workspace bash
```

For Intel XPU (Xe2 BMG GPUs such as the Arc Pro B60), build from the repository root, since the image copies the local checkout:

```bash
cd TileLang
docker build -f docker/Dockerfile.xpu -t tilelang_xpu .
docker run -it --device /dev/dri --shm-size=4G --name tilelang_xpu tilelang_xpu
```

See [Intel XPU container build](../docs/get_started/Installation.md#intel-xpu-container-build-bmg) for the PyTorch, oneAPI and GPU driver versions it pins.
