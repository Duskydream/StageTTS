# GPT-SoVITS V5 推理

在「设置 → 配音引擎」选择 **GPT-SoVITS V5**。该选项使用本地 `final` 分支的 **v5dev** 底模组合，配置文件为 `backend/tts_v5.yaml`。新安装的默认引擎仍是 GPT-SoVITS 原版。

使用支持 v5dev 的 GPT-SoVITS 安装和独立 Python 环境。按该安装的目录结构准备运行依赖及模型文件，其中 GPT 底模为 `GPT_SoVITS/pretrained_models/s1v3.ckpt`，SoVITS 底模为 `GPT_SoVITS/pretrained_models/gsv-v5-pretrained/s2Gv5dev.pth`。v5dev 服务仍通过 `api_v2.py` 启动。

自动托管模式下，在 `backend/.env` 配置：

```dotenv
GPT_SOVITS_V5_ROOT=/absolute/path/to/GPT-SoVITS-v5
GPT_SOVITS_V5_PYTHON=/absolute/path/to/v5-env/bin/python
GPT_SOVITS_V5_CONFIG=backend/tts_v5.yaml
GPT_SOVITS_V5_API_URL=http://127.0.0.1:9882
```

手动托管时使用 `TTS_AUTO_MANAGE=0`，将 `GPT_SOVITS_V5_API_URL` 指向独立运行的 v5dev 服务。原版 GPT-SoVITS、V5 和 CosyVoice 3 应各用自己的地址。

角色的「自定义权重」包含两项独立的 V5 路径。留空时，V5 使用底模及现有角色参考音。已有 V5 微调权重可以在此绑定。项目的原版权重继续供原引擎使用。切换引擎后，对需要试听的片段重新合成。内置训练设置继续管理原版 GPT-SoVITS 的训练配方。
