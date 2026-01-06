# HY-MT 混元翻译服务

基于腾讯混元 HY-MT1.5-1.8B 模型的 Docker 化翻译服务，支持 38 种语言互译。

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)

![界面预览](img/image.png)

## 特性

- 🚀 **GPU/CPU 自动检测** - 有 GPU 自动使用 GPU 加速，无 GPU 自动降级为 CPU 模式
- 🌍 **38 种语言支持** - 包括中英日韩法德俄等主流语言及多种方言
- 🎨 **美观的 Web 界面** - 支持明暗主题切换
- 📡 **RESTful API** - 兼容 OpenAI 格式，附带 Swagger 文档
- 🐳 **Docker 一键部署** - 开箱即用

## 快速开始

### 1. 下载模型

创建 `models` 文件夹，从 ModelScope 或 HuggingFace 下载 HY-MT1.5-1.8B 模型：

```bash
# 创建模型目录
mkdir -p models/HY-MT1.5-1.8B

# ModelScope 下载
pip install modelscope
modelscope download --model Tencent-Hunyuan/HY-MT1.5-1.8B --local_dir ./models/HY-MT1.5-1.8B

# 或 HuggingFace 下载
# huggingface-cli download tencent/HY-MT1.5-1.8B --local-dir ./models/HY-MT1.5-1.8B
```

模型目录结构应为：
```
models/
└── HY-MT1.5-1.8B/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    └── ...
```

### 2. 配置环境

```bash
cp .env.example .env
# 根据需要修改 .env 配置
```

### 3. 启动服务

**CPU 模式：**
```bash
docker compose up -d
```

**GPU 模式：**
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

### 4. 访问服务

- Web 界面: http://localhost:8080
- API 文档: http://localhost:8800/docs
- 健康检查: http://localhost:8800/health

## API 使用

### 简化翻译接口

```bash
curl -X POST http://localhost:8800/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world!", "target_lang": "zh"}'
```

**响应：**
```json
{
  "text": "Hello world!",
  "translated": "你好，世界！",
  "target_lang": "zh",
  "source_lang": null
}
```

### OpenAI 兼容接口

```bash
curl -X POST http://localhost:8800/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hy-mt",
    "messages": [{"role": "user", "content": "Translate to Chinese: Hello!"}],
    "max_tokens": 256
  }'
```

### 批量翻译

```bash
curl -X POST http://localhost:8800/batch_translate \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Hello", "World"], "target_lang": "zh"}'
```

## 支持的语言

| 分类 | 语言 |
|------|------|
| 常用语言 | 中文、英语、日语、韩语、法语、德语、西班牙语、葡萄牙语、俄语 |
| 亚洲语言 | 泰语、越南语、马来语、印尼语、菲律宾语、印地语、高棉语、缅甸语、孟加拉语、泰米尔语、泰卢固语、马拉地语、古吉拉特语 |
| 中东语言 | 阿拉伯语、波斯语、希伯来语、乌尔都语、土耳其语 |
| 欧洲语言 | 意大利语、荷兰语、波兰语、捷克语、乌克兰语 |
| 中国方言 | 繁体中文、粤语、藏语、维吾尔语、蒙古语、哈萨克语 |

## 配置说明

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| API_PORT | 8800 | API 服务端口 |
| WEB_PORT | 8080 | Web 界面端口 |
| MODEL_PATH | /models/HY-MT1.5-1.8B | 模型路径 |
| MAX_MODEL_LEN | 2048 | 最大上下文长度 |
| GPU_MEMORY_UTILIZATION | 0.9 | GPU 显存使用率 |

## 项目结构

```
hy-translate/
├── app/
│   └── server.py          # FastAPI 服务
├── web/
│   └── index.html         # Web 界面
├── models/                 # 模型文件 (需自行下载)
├── docker-compose.yml      # Docker 基础配置
├── docker-compose.gpu.yml  # GPU 扩展配置
├── Dockerfile
├── entrypoint.sh          # 容器启动脚本
├── .env.example           # 环境变量示例
└── README.md
```

## 致谢

- [Tencent Hunyuan HY-MT](https://github.com/Tencent-Hunyuan/HY-MT) - 混元翻译模型
- [Transformers](https://github.com/huggingface/transformers) - 模型推理框架

## License

MIT License - 详见 [LICENSE](LICENSE) 文件

模型使用需遵守腾讯混元模型许可协议。
