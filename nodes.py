"""
ComfyUI 自定义节点：通过中转站 / API 代理调用 Grok 图片生成

API 标准：xAI Grok Imagine API（OpenAI 兼容格式）
- 端点：POST /v1/images/generations（节点会自动拼接接口路径）
- 认证：Authorization: Bearer {api_key}
- 官方模型：grok-imagine-image
- 文档：https://docs.x.ai/developers/rest-api-reference/inference/images
"""

import base64
import json
from io import BytesIO

import numpy as np
import requests
import torch
from PIL import Image


# ============================================================
# 核心节点：文生图
# ============================================================

class GrokImageGenerate:
    """
    Grok 图片生成节点

    适用场景：
    - 直接调用 xAI 官方 API
    - 通过第三方中转站调用（base_url = 你的中转站地址）
    - 通过 API 代理 / 网关调用

    需要参数：
    - base_url:  中转站基础地址（节点自动拼接 /v1/images/generations）
    - api_key:   API 密钥 / 中转站令牌
    - model:     模型名称（中转站可能使用自定义名称如 grok-4.2-image 等）
    - prompt:    图片描述（英文效果更好）
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": (
                    "STRING",
                    {
                        "multiline": False,
                        "placeholder": "中转站地址，如 https://wish.sillydream.top（自动拼接接口路径）",
                        "tooltip": "输入中转站的基础地址，节点会自动拼接 /v1/images/generations 接口路径",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "multiline": False,
                        "placeholder": "API Key（中转站提供）",
                        "tooltip": "API 密钥，由中转站或 xAI 官方提供",
                    },
                ),
                "model": (
                    "STRING",
                    {
                        "multiline": False,
                        "placeholder": "中转站的模型标识，如 grok-imagine-image",
                        "tooltip": "模型标识名称，中转站可能使用自定义名称",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "描述你想生成的图片（英文提示词效果最好）",
                        "tooltip": "图片描述文本，建议使用英文提示词效果更好",
                    },
                ),
                "n": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 10,
                        "step": 1,
                        "display": "number",
                        "tooltip": "一次生成的图片数量，范围 1-10",
                    },
                ),
                "response_format": (
                    ["b64_json", "url"],
                    {
                        "default": "url",
                        "tooltip": "图片返回格式：b64_json 为 Base64 编码，url 为临时下载链接",
                    },
                ),
                "aspect_ratio": (
                    ["默认", "1:1", "4:3", "3:2", "16:9", "21:9", "9:16", "2:3", "3:4"],
                    {
                        "default": "默认",
                        "tooltip": "图片宽高比，部分模型可能忽略此参数，建议在提示词中同时写明比例",
                    },
                ),
                "resolution": (
                    ["默认", "1K", "2K"],
                    {
                        "default": "默认",
                        "tooltip": "输出分辨率，Grok 当前最高约 1K (1280x720)",
                    },
                ),
            },
            "optional": {
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFF,
                        "step": 1,
                        "display": "number",
                        "tooltip": "随机种子，相同种子和提示词可生成相似图片。0 表示随机",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "image/generation"

    def generate(
        self,
        base_url: str,
        api_key: str,
        model: str,
        prompt: str,
        n: int,
        response_format: str,
        aspect_ratio: str,
        resolution: str,
        seed: int = 0,
    ):
        # ---- 1. 构造请求地址（自动拼接接口路径） ----
        if "/v1/images/generations" in base_url:
            endpoint = base_url
        else:
            endpoint = base_url.rstrip("/") + "/v1/images/generations"

        # ---- 2. 构造请求体（xAI / OpenAI 标准格式） ----
        # aspect_ratio 和 resolution 选中非"默认"才发送
        payload = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "response_format": response_format,
        }
        if aspect_ratio != "默认":
            payload["aspect_ratio"] = aspect_ratio
        if resolution != "默认":
            payload["resolution"] = resolution
        if seed > 0:
            payload["seed"] = seed

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        print(f"[GrokImageGenerate] 请求地址: {endpoint}")
        print(f"[GrokImageGenerate] 模型: {model} | 数量: {n} | 比例: {aspect_ratio} | 分辨率: {resolution} | 格式: {response_format}")

        # ---- 3. 发送请求 ----
        try:
            resp = requests.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=180,
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"请求超时（180秒）。请检查：\n"
                f"  1. 网络是否能访问 {base_url}\n"
                f"  2. 中转站服务是否正常\n"
                f"  3. 是否需要代理/科学上网"
            )
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(
                f"无法连接到服务器。\n"
                f"  地址: {endpoint}\n"
                f"  错误: {e}\n"
                f"  请检查 base_url 是否正确、网络是否可达。"
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"网络请求失败: {e}")

        # ---- 4. 检查响应 ----
        if resp.status_code != 200:
            error_msg = f"API 返回错误 (HTTP {resp.status_code})"
            try:
                error_body = resp.json()
                error_msg += f"\n响应详情:\n{json.dumps(error_body, ensure_ascii=False, indent=2)}"
            except (json.JSONDecodeError, ValueError):
                error_msg += f"\n原始响应:\n{resp.text[:800]}"
            raise RuntimeError(error_msg)

        try:
            result = resp.json()
        except (json.JSONDecodeError, requests.exceptions.JSONDecodeError):
            raise RuntimeError(
                f"API 返回的不是有效 JSON。\n"
                f"请检查 base_url 是否正确指向 API 端点。\n"
                f"Content-Type: {resp.headers.get('Content-Type', 'N/A')}\n"
                f"原始响应 (前800字符):\n{resp.text[:800]}"
            )

        # ---- 5. 解析图片 ----
        data_list = result.get("data", [])
        if not data_list:
            raise RuntimeError(
                f"API 未返回任何图片数据。\n"
                f"完整响应:\n{json.dumps(result, ensure_ascii=False, indent=2)}"
            )

        images = []
        for i, item in enumerate(data_list):
            if response_format == "b64_json":
                b64_str = item.get("b64_json", "")
                if not b64_str:
                    raise RuntimeError(
                        f"第 {i+1} 张图片的 b64_json 为空。\n"
                        f"该数据项的可用字段: {list(item.keys())}\n"
                        f"数据项内容:\n{json.dumps(item, ensure_ascii=False, indent=2)[:500]}\n"
                        f"请尝试将 response_format 切换为 url"
                    )
                img_bytes = base64.b64decode(b64_str)
                img = Image.open(BytesIO(img_bytes))
            else:
                img_url = item.get("url", "")
                if not img_url:
                    raise RuntimeError(
                        f"第 {i+1} 张图片的 url 为空。\n"
                        f"该数据项的可用字段: {list(item.keys())}\n"
                        f"数据项内容:\n{json.dumps(item, ensure_ascii=False, indent=2)[:500]}\n"
                        f"请尝试将 response_format 切换为 b64_json"
                    )
                print(f"[GrokImageGenerate] 下载图片: {img_url[:100]}...")
                try:
                    img_resp = requests.get(img_url, timeout=60)
                    img_resp.raise_for_status()
                except requests.exceptions.RequestException as e:
                    raise RuntimeError(
                        f"下载第 {i+1} 张图片失败。\n"
                        f"URL: {img_url}\n"
                        f"错误: {e}\n"
                        f"如果是中转站，建议使用 b64_json 格式避免 URL 不可达。"
                    )
                img = Image.open(BytesIO(img_resp.content))

            # 统一转 RGB，然后转为 ComfyUI IMAGE 格式
            img = img.convert("RGB")
            arr = np.array(img).astype(np.float32) / 255.0          # (H, W, 3), [0, 1]
            tensor = torch.from_numpy(arr)[None, ...]               # (1, H, W, 3)
            images.append(tensor)

        # ---- 6. 合并多张图为 batch ----
        if len(images) == 1:
            batch = images[0]
        else:
            batch = torch.cat(images, dim=0)

        print(
            f"[GrokImageGenerate] ✓ 成功！生成 {len(images)} 张图片 "
            f"({batch.shape[2]}x{batch.shape[1]})"
        )

        return (batch,)


# ============================================================
# 高级节点：支持图生图 / 编辑（需中转站支持 image 参数）
# ============================================================

class GrokImageGenerateAdvanced:
    """
    Grok 图片生成（高级版）

    在基础功能之上增加：
    - 可选输入图片（图生图 / 编辑模式）
    - 部分中转站 / xAI 新接口支持传入 image 参数进行图片编辑

    注意：图生图功能取决于你使用的中转站是否支持 image 参数，
    如果报错 "unexpected parameter: image"，请使用基础版节点。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": (
                    "STRING",
                    {
                        "multiline": False,
                        "placeholder": "中转站地址，如 https://wish.sillydream.top（自动拼接接口路径）",
                        "tooltip": "输入中转站的基础地址，节点会自动拼接 /v1/images/generations 接口路径",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "multiline": False,
                        "placeholder": "API Key（中转站提供）",
                        "tooltip": "API 密钥，由中转站或 xAI 官方提供",
                    },
                ),
                "model": (
                    "STRING",
                    {
                        "multiline": False,
                        "placeholder": "中转站的模型标识，如 grok-imagine-image",
                        "tooltip": "模型标识名称，中转站可能使用自定义名称",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "描述你想生成的图片（英文提示词效果最好）",
                        "tooltip": "图片描述文本，建议使用英文提示词效果更好",
                    },
                ),
                "n": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 10,
                        "step": 1,
                        "display": "number",
                        "tooltip": "一次生成的图片数量，范围 1-10",
                    },
                ),
                "response_format": (
                    ["b64_json", "url"],
                    {
                        "default": "url",
                        "tooltip": "图片返回格式：b64_json 为 Base64 编码，url 为临时下载链接",
                    },
                ),
                "aspect_ratio": (
                    ["默认", "1:1", "4:3", "3:2", "16:9", "21:9", "9:16", "2:3", "3:4"],
                    {
                        "default": "默认",
                        "tooltip": "图片宽高比，部分模型可能忽略此参数，建议在提示词中同时写明比例",
                    },
                ),
                "resolution": (
                    ["默认", "1K", "2K"],
                    {
                        "default": "默认",
                        "tooltip": "输出分辨率，Grok 当前最高约 1K (1280x720)",
                    },
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "default": None,
                        "tooltip": "输入图片用于图生图或编辑模式，需中转站支持 image 参数",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFF,
                        "step": 1,
                        "display": "number",
                        "tooltip": "随机种子，相同种子和提示词可生成相似图片。0 表示随机",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "image/generation"

    def generate(
        self,
        base_url: str,
        api_key: str,
        model: str,
        prompt: str,
        n: int,
        response_format: str,
        aspect_ratio: str,
        resolution: str,
        image: torch.Tensor = None,
        seed: int = 0,
    ):
        # 自动拼接接口路径
        if "/v1/images/generations" in base_url:
            endpoint = base_url
        else:
            endpoint = base_url.rstrip("/") + "/v1/images/generations"

        payload = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "response_format": response_format,
        }
        if aspect_ratio != "默认":
            payload["aspect_ratio"] = aspect_ratio
        if resolution != "默认":
            payload["resolution"] = resolution
        if seed > 0:
            payload["seed"] = seed

        # 可选：图生图 / 编辑模式
        if image is not None:
            # ComfyUI IMAGE: (B, H, W, 3) float32 [0,1] → PNG bytes → base64
            img_np = (image[0].cpu().numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np)
            buf = BytesIO()
            pil_img.save(buf, format="PNG")
            payload["image"] = base64.b64encode(buf.getvalue()).decode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        try:
            resp = requests.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=180,
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"请求超时（180秒）。请检查：\n"
                f"  1. 网络是否能访问 {base_url}\n"
                f"  2. 中转站服务是否正常\n"
                f"  3. 是否需要代理/科学上网"
            )
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(
                f"无法连接到服务器。\n"
                f"  地址: {endpoint}\n"
                f"  错误: {e}\n"
                f"  请检查 base_url 是否正确、网络是否可达。"
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"网络请求失败: {e}")

        if resp.status_code != 200:
            try:
                err = resp.json()
                raise RuntimeError(
                    f"API 错误 (HTTP {resp.status_code}):\n"
                    f"{json.dumps(err, ensure_ascii=False, indent=2)}"
                )
            except (json.JSONDecodeError, ValueError):
                raise RuntimeError(f"API 错误 (HTTP {resp.status_code}): {resp.text[:500]}")

        try:
            result = resp.json()
        except (json.JSONDecodeError, requests.exceptions.JSONDecodeError):
            raise RuntimeError(
                f"API 返回的不是有效 JSON。\n"
                f"请检查 base_url 是否正确指向 API 端点。\n"
                f"Content-Type: {resp.headers.get('Content-Type', 'N/A')}\n"
                f"原始响应 (前800字符):\n{resp.text[:800]}"
            )

        data_list = result.get("data", [])
        if not data_list:
            raise RuntimeError("API 未返回图片数据")

        images = []
        for item in data_list:
            if response_format == "b64_json":
                b64_str = item.get("b64_json", "")
                if not b64_str:
                    raise RuntimeError(
                        f"第 {i+1} 张图片的 b64_json 为空。\n"
                        f"该数据项的可用字段: {list(item.keys())}\n"
                        f"数据项内容:\n{json.dumps(item, ensure_ascii=False, indent=2)[:500]}\n"
                        f"请尝试将 response_format 切换为 url"
                    )
                img_bytes = base64.b64decode(b64_str)
                img = Image.open(BytesIO(img_bytes))
            else:
                img_url = item.get("url", "")
                if not img_url:
                    raise RuntimeError(
                        f"第 {i+1} 张图片的 url 为空。\n"
                        f"该数据项的可用字段: {list(item.keys())}\n"
                        f"数据项内容:\n{json.dumps(item, ensure_ascii=False, indent=2)[:500]}\n"
                        f"请尝试将 response_format 切换为 b64_json"
                    )
                img_resp = requests.get(img_url, timeout=60)
                img_resp.raise_for_status()
                img = Image.open(BytesIO(img_resp.content))

            img = img.convert("RGB")
            arr = np.array(img).astype(np.float32) / 255.0
            tensor = torch.from_numpy(arr)[None, ...]
            images.append(tensor)

        batch = images[0] if len(images) == 1 else torch.cat(images, dim=0)
        return (batch,)


# ============================================================
# ComfyUI 节点注册
# ============================================================

NODE_CLASS_MAPPINGS = {
    "GrokImageGenerate": GrokImageGenerate,
    "GrokImageGenerateAdvanced": GrokImageGenerateAdvanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GrokImageGenerate": "Bqx-GrokIMG",
    "GrokImageGenerateAdvanced": "Bqx-GrokIMG Advanced",
}
