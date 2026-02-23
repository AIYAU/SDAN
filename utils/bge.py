"""
简洁版 SiliconFlow API 封装，用于替代 BERT
"""
import requests
import torch
import numpy as np


class SiliconFlowModel:
    """SiliconFlow 嵌入模型，完全兼容 BERT 接口"""
    
    def __init__(self, api_key, model="BAAI/bge-large-en-v1.5"):
        """
        初始化模型
        api_key: SiliconFlow API 密钥
        model: 模型名称
            - BAAI/bge-large-zh-v1.5: 中英文通用，1024维
            - BAAI/bge-m3: 多语言，1024维
        """
        self.api_key = api_key
        self.model = model
        self.url = "https://api.siliconflow.cn/v1/embeddings"
    
    def eval(self):
        """兼容 BERT 的 eval() 方法"""
        return self
    
    def __call__(self, texts=None, **kwargs):
        """
        调用 API 获取嵌入向量
        texts: 文本列表（从 tokenizer 传入）
        返回: 模拟 BERT 输出格式的对象
        """
        # 从参数中提取文本
        if texts is None and 'texts' in kwargs:
            texts = kwargs['texts']
        
        # 调用 API
        payload = {"model": self.model, "input": texts}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(self.url, json=payload, headers=headers)
        
        # 如果出错，打印详细信息
        if response.status_code != 200:
            print(f"API 错误: {response.status_code}")
            print(f"错误信息: {response.text}")
        
        response.raise_for_status()
        result = response.json()
        
        # 提取嵌入向量并转为 tensor
        embeddings = [item['embedding'] for item in result['data']]
        embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32)
        
        # 模拟 BERT 输出格式
        class Output:
            def __init__(self, emb):
                # BERT 的 last_hidden_state 是 (batch, seq_len, dim)
                # 我们只需要 [CLS] token，所以 seq_len=1
                self.last_hidden_state = emb.unsqueeze(1)
        
        return Output(embeddings_tensor)


class SiliconFlowTokenizer:
    """模拟 BERT Tokenizer，直接传递文本"""
    
    def __call__(self, texts, padding=True, truncation=True, return_tensors=None, **kwargs):
        """
        接收文本，返回字典（兼容 BERT tokenizer 接口）
        texts: 文本或文本列表
        """
        if isinstance(texts, str):
            texts = [texts]
        return {'texts': texts}


# ============= 使用示例 =============
if __name__ == "__main__":
    # API 密钥
    API_KEY = "sk-jqfchwqyyallcizqhumepgoaypixpkobrvqohxfmwxleztla"
    
    # 初始化模型和 tokenizer（完全模拟 BERT 的用法）
    model = SiliconFlowModel(API_KEY, model="Qwen/Qwen3-Embedding-0.6B")
    model.eval()
    tokenizer = SiliconFlowTokenizer()
    
    # 测试标签（模拟 train.py 中的用法）
    labels = ["Alfalfa", "Corn notill", "Corn mintill", "Grass pasture"]
    
    # 编码并获取嵌入（与 BERT 用法完全一致）
    encoded_inputs = tokenizer(labels, padding=True, truncation=True, return_tensors='pt')
    
    with torch.no_grad():
        outputs = model(**encoded_inputs)
    
    # 获取语义映射（与 BERT 完全一致）
    semantic_mapping = outputs.last_hidden_state[:, 0, :]  # (num_classes, 768)
    
    print(f"嵌入向量形状: {semantic_mapping.shape}")
    print(f"第一个标签的嵌入向量: {semantic_mapping[0][:5]}")
    
    # 转为 numpy（如果需要）
    semantic_mapping_np = semantic_mapping.cpu().numpy()
    print(f"numpy 形状: {semantic_mapping_np.shape}")