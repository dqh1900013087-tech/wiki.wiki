name=sglang-dqh-1128-new
workspace=/home/d00934833/workspace
image=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060

devices=()
for id in {0..7}; do
  devices+=(--device "/dev/davinci${id}")
done

docker run -d --name "$name" --runtime=runc \
  --privileged --network=host --ipc=shareable --shm-size=1024g \
  --security-opt label=disable \
  "${devices[@]}" \
  --device /dev/davinci_manager \
  --device /dev/hisi_hdc \
  --mount "type=bind,source=$workspace,target=/workspace" \
  -v /home:/home:rslave \
  -v /mnt:/mnt \
  -v /data:/data \
  -v /var/queue_schedule:/var/queue_schedule \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  "$image" /bin/sleep infinity