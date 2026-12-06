export http_proxy="http://star-proxy.oa.com:3128";
export https_proxy="http://star-proxy.oa.com:3128";
pip install timm==0.3.2;
pip install -r requirements.txt;
# pip install byol-pytorch;
cp -r ./Pointnet2_PyTorch/pointnet2_ops_lib pointnet2_ops_lib;
cd pointnet2_ops_lib;
python3 setup.py build;
python3 setup.py install;
cd ..;
pip install ./KNN_CUDA-0.2-py3-none-any.whl;
mkdir /root/.cache/torch/;
mkdir /root/.cache/torch/hub/;
mkdir /root/.cache/torch/hub/checkpoints/;
cp ./ckpt/dino_vitbase8_pretrain.pth /root/.cache/torch/hub/checkpoints/dino_vitbase8_pretrain.pth;
cp ./jx_vit_base_p16_224-80ecf9dd.pth /root/.cache/torch/hub/checkpoints/;
OMP_NUM_THREADS=1 python3 -m torch.distributed.launch --nproc_per_node=1 main_pretrain.py    \
--accum_iter 16 \
--lr 0.003 \
--batch_size 8  \
--output_dir ./ssl_outputv2 \


CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 python3 -m torch.distributed.launch --master_port 2556 --nproc_per_node=1 fusion_pretrain.py    --accum_iter 16 --lr 0.0003 --batch_size 8  --output_dir ./ssl_outputv2