# Bqx-GrokIMG

ComfyUI 自定义节点，通过中转站调用 xAI Grok 图片生成 API。

## 安装

下载后放到 ComfyUI 的 `custom_nodes` 目录：

```
ComfyUI/
  custom_nodes/
    comfyui-grok-image/
      __init__.py
      nodes.py
      requirements.txt
```

依赖在首次运行时会自动安装，也可手动安装：

```
pip install requests pillow numpy torch
```

## 使用

在 ComfyUI 画布空白区域双击，搜索 `Bqx-GrokIMG` 即可添加节点。基础版用于文生图，Advanced 版本额外支持输入参考图进行图生图。

## 节点

### Bqx-GrokIMG（基础版）

文生图，填入中转站地址、API Key、模型名和提示词即可生成图片。

### Bqx-GrokIMG Advanced（高级版）

在基础版上增加图片输入，支持图生图 / 编辑模式（需中转站支持 `image` 参数）。

## 参数说明

| 参数 | 说明 |
|------|------|
| base_url | 中转站基础地址，节点自动拼接 `/v1/images/generations` |
| api_key | API 密钥，由中转站提供 |
| model | 模型标识，中转站可能使用自定义名称 |
| prompt | 图片描述，英文提示词效果最好 |
| n | 单次生成数量，1-10 |
| response_format | `url` 返回临时下载链接，`b64_json` 返回 Base64 编码 |
| aspect_ratio | 宽高比，Grok 目前仅 16:9 / 9:16 比较稳定 |
| resolution | 分辨率，当前约 1K (1280x720) |
| seed | 随机种子，相同种子和提示词可复现结果。0 为随机 |

## 说明

- 只支持 OpenAI 兼容的图片生成接口（`POST /v1/images/generations`）
- 使用前请确认中转站已支持 Grok 图片模型
- aspect_ratio 和 resolution 部分模型可能忽略，建议在提示词中同时描述
