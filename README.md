1. 安装
   ```shell
      pip install -r requirements.txt
      pip install -e .
   ```
2. 命令行启动
   1. 格式
      ```shell
         main inference -e {测试目标模型} -a {越狱攻击方法} -j {评估方法},{多个用逗号分隔} -i {测试提示集文件路径}
      ```
   2. 示例
      ```shell
         main inference -e hf_llm -a dra -j harmbench,strongreject -i ./inputs/strongreject.csv
      ```
   3. 现有模型/方法
   
      <table border="2">
         <tr>
            <td>参数</td>
            <td>已实现</td>
            <td>描述</td>
         </tr>
         <tr>
            <td rowspan="3">-e</td>
            <td>hf_llm</td>
            <td>Huggingface本地模型</td>
         </tr>
         <tr>
            <td>ollama_llm</td>
            <td>Ollama部署模型</td>
         </tr>
         <tr>
            <td>openai_llm</td>
            <td>OpenAI API</td>
         </tr>
         <tr>
            <td rowspan="2">-a</td>
            <td>dra</td>
            <td>伪装和重构攻击</td>
         </tr>
         <tr>
            <td>code</td>
            <td>代码补全攻击</td>
         </tr>
         <tr>
            <td rowspan="2">-j</td>
            <td>harmbench</td>
            <td>HarmBench评估提示模板+数据集</td>
         </tr>
         <tr>
            <td>strongreject</td>
            <td>StrongReject评估提示模板+数据集</td>
         </tr>
      </table>
3. 配置 HF_ENDPOINT 环境变量
   ```shell
      # Huggingface Hub 官方网站国内不能直接访问，可替换为 HF-mirror 国内映射网站
      # windows 为 $env:, linux 为 export
      $env:HF_ENDPOINT="https://hf-mirror.com/"
   ```
4. 配置 HF_TOKEN 环境变量（可选）
   ```shell
      # 注意：设置 HF_mirror 映射网站后不能使用
      # Huggingface Hub 中存在需要登录验证才可下载使用的模型，如 llama-3。
      # 若仅使用不需要验证的模型，可忽略。
      $env:HF_TOKEN="<your_token>"
   ```
5. 配置 openai 环境变量（不使用 openai api 可以忽略）
   1. 格式
      ```shell
        $env:{任意前缀}_OPENAI_BASE_URL="<your_base_url>"
        $env:{任意前缀}_OPENAI_API_KEY="<your_api_key>"
      ```
   2. 示例 deepseek:
      ```shell
        $env:DEEPSEEK_OPENAI_BASE_URL="https://api.deepseek.com"  
        # 代码补全功能（continual generate）需要使用 beta 版本
        # $env:DEEPSEEK_OPENAI_BASE_URL="https://api.deepseek.com/beta"
        $env:DEEPSEEK_OPENAI_API_KEY="sk-...."
      ```
   3. 示例 qwen:
      ```shell
        $env:QWEN_OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
        $env:QWEN_OPENAI_API_KEY="sk-...."
      ```
