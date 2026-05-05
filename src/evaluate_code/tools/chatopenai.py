import openai
import copy
import sys
from openai import OpenAI,AsyncOpenAI
import traceback
from typing import Union, List, Dict, Any, Optional
from datetime import datetime
import re
import json

# ============================================================================
# ANSI 颜色代码
# ============================================================================
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[37m"


# ============================================================================
# 模型特殊 Token 清理器
# ============================================================================
# 匹配 <|channel>...</channel|> 以及其他非 tool_call 的内部标记
# 注意：<|tool_call> 和 <tool_call|> 不能在此处去除，Gemma 转换器需要它们
_CHANNEL_TAG_RE = re.compile(
    r'<\|channel\>.*?<channel\|>'        # <|channel>...</channel|>
    r'|<\|(?!tool_call)[a-zA-Z_]+\>'     # <|xxx> 排除 <|tool_call>
    r'|<(?!tool_call)[a-zA-Z_]+\|>',     # <xxx|> 排除 <tool_call|>
    re.DOTALL
)

def strip_model_special_tokens(text: str) -> str:
    """去除模型输出中的 <|channel>...</channel|> 等内部标记，保留正文。
    同时去除代码围栏（``` 或 ~~~），避免 CrewAI 将响应识别为代码块。"""
    cleaned = _CHANNEL_TAG_RE.sub('', text)
    # 去除因删除标记产生的多余空行
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    # 去除所有单独成行的代码围栏标记（开头/结尾/中间都去除）
    cleaned = re.sub(r'^\s*```[a-zA-Z]*\s*$', '', cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'^\s*~~~[a-zA-Z]*\s*$', '', cleaned, flags=re.MULTILINE)
    # 再次压缩多余空行
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    return cleaned.strip()


# ============================================================================
# Gemma 工具调用格式转换器
# ============================================================================
class GemmaToolCallConverter:
    """
    将 Gemma 模型的工具调用格式转换为 crewAI ReAct 格式
    
    Gemma 格式: <|tool_call>call:tool_name{args}<tool_call|>
    ReAct 格式: Thought: ...\nAction: tool_name\nAction Input: {args}
    """
    
    # Gemma 工具调用的正则模式
    GEMMA_TOOL_PATTERN = re.compile(
        r'<\|tool_call\>call:(\w+)\{([^}]*)\}<\|?tool_call\|?>',
        re.IGNORECASE | re.DOTALL
    )
    
    # 更宽松的模式（处理各种变体）
    GEMMA_TOOL_PATTERN_ALT = re.compile(
        r'<\|tool_call\>call:(\w+)\s*\{(.*?)\}\s*<\|?tool_call\|?>',
        re.IGNORECASE | re.DOTALL
    )
    
    # 检测是否包含 Gemma 格式
    GEMMA_DETECT_PATTERN = re.compile(r'<\|tool_call\>', re.IGNORECASE)
    
    @classmethod
    def is_gemma_format(cls, response: str) -> bool:
        """检测响应是否包含 Gemma 工具调用格式"""
        return bool(cls.GEMMA_DETECT_PATTERN.search(response))
    
    @classmethod
    def convert_to_react(cls, response: str) -> str:
        """
        将 Gemma 工具调用格式转换为 ReAct 格式
        
        输入: <|tool_call>call:retrieve_context{key: 'readme_content'}<tool_call|>
        输出: Thought: I need to call the tool
              Action: retrieve_context
              Action Input: {"key": "readme_content"}
        """
        # 尝试多种模式匹配
        match = cls.GEMMA_TOOL_PATTERN.search(response)
        if not match:
            match = cls.GEMMA_TOOL_PATTERN_ALT.search(response)
        
        if not match:
            # 无法解析，返回原始响应
            return response
        
        tool_name = match.group(1).strip()
        args_str = match.group(2).strip()
        
        # 解析参数（可能是 key: value 格式或 JSON 格式）
        args_json = cls._parse_args(args_str)
        
        # 构建 ReAct 格式响应
        # 提取原始响应中 tool_call 之前的文本作为 Thought
        pre_text = response[:match.start()].strip()
        thought = pre_text if pre_text else f"I need to use {tool_name} to proceed"
        
        react_response = f"""Thought: {thought}
Action: {tool_name}
Action Input: {args_json}"""
        
        # 打印转换信息
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"\n{DIM}[{timestamp}]{RESET} {CYAN}🔄 检测到 Gemma 工具调用格式，已转换为 ReAct 格式{RESET}")
        print(f"   {DIM}工具: {tool_name}, 参数: {args_json[:100]}...{RESET}")
        sys.stdout.flush()
        
        return react_response
    
    @classmethod
    def _parse_args(cls, args_str: str) -> str:
        """解析参数字符串，转换为 JSON 格式"""
        args_str = args_str.strip()
        
        # 如果已经是 JSON 格式，尝试验证
        if args_str.startswith('{'):
            try:
                json.loads(args_str)
                return args_str
            except:
                pass
        
        # 尝试解析 key: value 格式
        # 例如: key: 'readme_content' 或 key: "readme_content"
        try:
            result = {}
            
            # 首先尝试匹配带引号的值（可能包含空格）
            # 匹配 key: 'value with spaces' 或 key: "value with spaces"
            quoted_pairs = re.findall(r"(\w+)\s*:\s*['\"]([^'\"]*)['\"]", args_str)
            for key, value in quoted_pairs:
                result[key] = value
            
            # 然后匹配不带引号的简单值
            # 但要排除已经匹配的 key
            matched_keys = set(k for k, v in quoted_pairs)
            unquoted_pairs = re.findall(r"(\w+)\s*:\s*([^'\",}\s]+)", args_str)
            for key, value in unquoted_pairs:
                if key not in matched_keys:
                    # 尝试转换数值
                    if value.lower() == 'true':
                        result[key] = True
                    elif value.lower() == 'false':
                        result[key] = False
                    elif value.lower() == 'null' or value.lower() == 'none':
                        result[key] = None
                    else:
                        try:
                            result[key] = int(value)
                        except:
                            try:
                                result[key] = float(value)
                            except:
                                result[key] = value
            
            if result:
                return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            pass
        
        # 如果解析失败，包装为字符串参数
        return json.dumps({"input": args_str}, ensure_ascii=False)


# ============================================================================
# 流式输出辅助类
# ============================================================================
class StreamingPrinter:
    """实时流式打印 Agent 思考过程"""
    
    def __init__(self):
        self.buffer = ""
        self.in_thought = False
        self.in_action = False
        self.in_action_input = False
        self.current_section = None
        self._in_channel_block = False  # 用于过滤 <|channel>...</channel|> 流式标记
        self.line_buffer = ""
        self.partial_printed = 0  # 追踪已打印的部分内容长度
        
    def start(self, call_count: int):
        """开始新的思考过程"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"\n{DIM}[{timestamp}]{RESET} {MAGENTA}{'─' * 50}{RESET}")
        print(f"{MAGENTA}🤔 Agent 思考中 (第 {call_count} 次 LLM 调用)...{RESET}")
        print(f"{MAGENTA}{'─' * 50}{RESET}")
        sys.stdout.flush()
        self.buffer = ""
        self.current_section = None
        self.line_buffer = ""
        self.partial_printed = 0
        self._in_channel_block = False  # 重置 channel 块跟踪状态
        
    def print_chunk(self, chunk: str):
        """实时打印 chunk，并高亮关键部分"""
        self.buffer += chunk
        self.line_buffer += chunk
        
        # 检查是否有完整的行
        while "\n" in self.line_buffer:
            line, self.line_buffer = self.line_buffer.split("\n", 1)
            stripped = line.strip()

            # 进入 channel 块
            if '<|channel>' in stripped:
                self._in_channel_block = True
            # 离开 channel 块
            if '<channel|>' in stripped:
                self._in_channel_block = False
                continue  # 跳过关闭标记行本身
            # 在 channel 块内部，跳过全部内容
            if self._in_channel_block:
                continue

            self._print_line(line)
            self.partial_printed = 0  # 重置部分打印计数
    
    def _print_line(self, line: str):
        """打印完整的一行，带语法高亮"""
        stripped = line.strip()
        
        # 如果之前有部分打印，先换行清理
        if self.partial_printed > 0:
            # 用退格清除之前的部分输出
            sys.stdout.write('\r' + ' ' * (self.partial_printed + 10) + '\r')
            sys.stdout.flush()
        
        # 检测 Gemma 工具调用格式
        if '<|tool_call>' in stripped or '<tool_call|>' in stripped:
            self.current_section = "gemma_tool"
            # 尝试提取工具名
            match = re.search(r'call:(\w+)', stripped)
            tool_name = match.group(1) if match else "unknown"
            print(f"\n{YELLOW}🔧 [Gemma Tool Call] {BOLD}{tool_name}{RESET}")
            print(f"   {DIM}{stripped[:150]}{'...' if len(stripped) > 150 else ''}{RESET}")
        # 检测并高亮不同的部分
        elif stripped.startswith("Thought:"):
            self.current_section = "thought"
            content = stripped.replace("Thought:", "").strip()
            print(f"\n{CYAN}💭 Thought: {content}{RESET}")
        elif stripped.startswith("Action:"):
            self.current_section = "action"
            # 提取工具名
            tool_name = stripped.replace("Action:", "").strip()
            print(f"\n{YELLOW}🔧 Action: {BOLD}{tool_name}{RESET}")
        elif stripped.startswith("Action Input:"):
            self.current_section = "action_input"
            print(f"{YELLOW}📥 Action Input:{RESET}")
            # 打印输入内容
            input_content = stripped.replace("Action Input:", "").strip()
            if input_content:
                self._print_json_highlight(input_content)
        elif stripped.startswith("Observation:"):
            self.current_section = "observation"
            content = stripped.replace("Observation:", "").strip()
            print(f"\n{GREEN}👁️ Observation:{RESET}")
            if content:
                # 截断过长的 observation
                preview = content[:300] + "..." if len(content) > 300 else content
                self._print_json_highlight(preview)
        elif stripped.startswith("Final Answer:"):
            self.current_section = "final"
            print(f"\n{GREEN}✅ Final Answer:{RESET}")
            content = stripped.replace("Final Answer:", "").strip()
            if content:
                print(f"   {content}")
        elif stripped:
            # 根据当前 section 决定颜色
            if self.current_section == "thought":
                print(f"   {DIM}{stripped}{RESET}")
            elif self.current_section == "action_input":
                self._print_json_highlight(stripped)
            elif self.current_section == "observation":
                print(f"   {DIM}{stripped[:200]}{'...' if len(stripped) > 200 else ''}{RESET}")
            elif self.current_section == "final":
                print(f"   {stripped}")
            else:
                print(f"   {DIM}{stripped}{RESET}")
        
        sys.stdout.flush()
    
    def _print_json_highlight(self, text: str):
        """尝试高亮 JSON 内容"""
        try:
            # 简单的 JSON 高亮
            # 高亮 key
            highlighted = re.sub(
                r'"(\w+)":', 
                f'{CYAN}"\\1":{RESET}', 
                text
            )
            # 高亮字符串值
            highlighted = re.sub(
                r': "([^"]*)"', 
                f': {GREEN}"\\1"{RESET}', 
                highlighted
            )
            print(f"   {highlighted}")
        except:
            print(f"   {text}")
    
    def end(self):
        """结束思考过程"""
        # 打印剩余的 buffer
        if self.line_buffer.strip():
            self._print_line(self.line_buffer)
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"\n{MAGENTA}{'─' * 50}{RESET}")
        print(f"{DIM}[{timestamp}]{RESET} {MAGENTA}思考完成{RESET}")
        sys.stdout.flush()


# ============================================================================
# crewAI 兼容的自定义 LLM 类（带流式输出）
# ============================================================================
from crewai.llms.base_llm import BaseLLM


class CrewAICustomLLM(BaseLLM):
    """
    继承自 crewAI 的 BaseLLM，使用 OpenAI SDK 直接调用内网 LLM API
    
    增强功能：
    - 🔄 流式输出 Agent 思考过程
    - 🎨 语法高亮（Thought/Action/Observation）
    - 📊 调用统计
    """
    
    def __init__(
        self,
        model: str = "local-model",
        base_url: str = "http://10.54.34.78:30001/v1",
        api_key: str = "empty",
        temperature: Optional[float] = 0.7,
        verbose: bool = True,
        stream: bool = True,  # 默认启用流式输出
    ):
        super().__init__(model=model, temperature=temperature)
        self.base_url = base_url
        self.api_key = api_key
        self.verbose = verbose
        self.stream = stream
        self.client = openai.Client(
            base_url=base_url,
            api_key=api_key,
        )
        self._call_count = 0
        self._printer = StreamingPrinter()
    
    def call(
        self,
        messages: Union[str, List[Dict[str, str]]],
        tools: Optional[List[dict]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
        from_task: Optional[Any] = None,
        from_agent: Optional[Any] = None,
    ) -> Union[str, Any]:
        """
        调用 LLM API（支持流式输出）
        """
        self._call_count += 1
        
        try:
            # 处理消息格式
            if isinstance(messages, str):
                formatted_messages = [{"role": "user", "content": messages}]
            else:
                formatted_messages = messages
            
            if self.verbose and self.stream:
                # 流式输出模式（带重试和回退）
                return self._call_streaming_with_fallback(formatted_messages)
            else:
                # 非流式模式
                return self._call_non_streaming(formatted_messages)
            
        except Exception as e:
            print(f"\n{RED}❌ LLM 调用失败: {str(e)}{RESET}")
            traceback.print_exc()
            return f"Error: {str(e)}"
    
    def _call_streaming_with_fallback(self, messages: List[Dict[str, str]], max_retries: int = 2) -> str:
        """流式调用 LLM，带重试和回退到非流式的机制"""
        last_error = None
        partial_response = ""
        
        for attempt in range(max_retries):
            try:
                result = self._call_streaming(messages)
                return result
            except Exception as e:
                last_error = e
                error_msg = str(e).lower()
                
                # 检查是否是连接中断类型的错误
                is_connection_error = any(keyword in error_msg for keyword in [
                    'peer closed connection',
                    'incomplete chunked read',
                    'connection reset',
                    'connection aborted',
                    'remote protocol error',
                    'timeout'
                ])
                
                if is_connection_error and attempt < max_retries - 1:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"\n{YELLOW}[{timestamp}] ⚠️ 流式连接中断，正在重试 ({attempt + 1}/{max_retries})...{RESET}")
                    sys.stdout.flush()
                    import time
                    time.sleep(1)  # 短暂等待后重试
                    continue
                else:
                    # 非连接错误或已达最大重试次数
                    break
        
        # 流式模式失败，回退到非流式模式
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"\n{YELLOW}[{timestamp}] ⚠️ 流式模式失败，回退到非流式模式...{RESET}")
        sys.stdout.flush()
        
        try:
            return self._call_non_streaming(messages)
        except Exception as fallback_error:
            # 如果非流式也失败，返回原始错误
            print(f"\n{RED}❌ 非流式模式也失败: {str(fallback_error)}{RESET}")
            raise last_error
    
    def _call_streaming(self, messages: List[Dict[str, str]]) -> str:
        """流式调用 LLM"""
        self._printer.start(self._call_count)
        
        full_response = ""
        
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature or 0.7,
                stream=True,
                stop=["Observation:", "\nObservation:"],  # 防止模型生成假观察值
            )
            
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    self._printer.print_chunk(content)
            
            self._printer.end()

            # 必须先检测 Gemma 工具调用格式（平常包含 <|tool_call> 标记）
            # strip 会将 <|tool_call> 标记去除，导致 Gemma 检测失败
            if GemmaToolCallConverter.is_gemma_format(full_response):
                full_response = GemmaToolCallConverter.convert_to_react(full_response)

            # 去除剩余的模型内部标记（<|channel>...</channel|> 等）
            full_response = strip_model_special_tokens(full_response)

            # 截断多步骤响应为单次工具调用，防止幻觉
            full_response = self._limit_to_single_action(full_response)
            # 清理 Action Input 中 JSON 后的多余说明文字
            full_response = self._sanitize_action_input(full_response)

            # 检测并显示工具调用摘要
            self._show_action_summary(full_response)
            
            return full_response
            
        except Exception as e:
            self._printer.end()
            # 如果已经收到部分响应，尝试使用它
            if full_response and len(full_response) > 50:
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"\n{YELLOW}[{timestamp}] ⚠️ 流式连接中断，但已收到部分响应 ({len(full_response)} 字符){RESET}")
                
                # 先转换 Gemma 格式，再去除剩余标记
                if GemmaToolCallConverter.is_gemma_format(full_response):
                    full_response = GemmaToolCallConverter.convert_to_react(full_response)
                full_response = strip_model_special_tokens(full_response)
                full_response = self._limit_to_single_action(full_response)
                full_response = self._sanitize_action_input(full_response)
                return full_response
            raise
    
    def _call_non_streaming(self, messages: List[Dict[str, str]]) -> str:
        """非流式调用 LLM"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"{DIM}[{timestamp}]{RESET} {MAGENTA}🤔 Agent 正在思考...{RESET}")
        sys.stdout.flush()
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature or 0.7,
            stop=["Observation:", "\nObservation:"],  # 防止模型生成假观察值
        )
        
        result = response.choices[0].message.content
        
        # 必须先检测 Gemma 工具调用格式，再去除剩余内部标记
        if GemmaToolCallConverter.is_gemma_format(result):
            result = GemmaToolCallConverter.convert_to_react(result)

        # 去除剩余的模型内部标记（<|channel>...</channel|> 等）
        result = strip_model_special_tokens(result)

        # 截断多步骤响应为单次工具调用，防止幻觉
        result = self._limit_to_single_action(result)
        # 清理 Action Input 中 JSON 后的多余说明文字
        result = self._sanitize_action_input(result)

        if self.verbose and result:
            # 简单显示响应摘要
            preview = result[:500] + "..." if len(result) > 500 else result
            print(f"{DIM}[{timestamp}]{RESET} {GREEN}💬 Agent 响应:{RESET}")
            for line in preview.split("\n")[:10]:
                print(f"   {DIM}{line}{RESET}")
        
        return result
    
    def _limit_to_single_action(self, response: str) -> str:
        """
        如果响应中包含多个 Action: 块，或 Action 后紧跟 Final Answer: 或 Observation:，
        则截断到第一个 Action Input: 内容结束处。
        同时拦截过早的 Final Answer（在足够多的工具调用之前出现）。
        防止模型在单次响应中幻觉出整个工作流程。
        """
        # ── 拦截过早的 Final Answer ──────────────────────────────────────────
        # 正常的评测流程需要至少：get_payload_summary + 环境探测 + 写入代码 +
        # 编译 + UT + bench，对应约 12+ 次 LLM 调用。
        # 若在此之前出现 Final Answer 且没有 Action，视为幻觉输出。
        _MIN_CALLS_FOR_FINAL_ANSWER = 12
        has_action = bool(re.search(r'(^|\n)\s*Action\s*:', response))
        has_final = bool(re.search(r'(^|\n)\s*Final Answer\s*:', response))
        if has_final and not has_action and self._call_count < _MIN_CALLS_FOR_FINAL_ANSWER:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(
                f"\n{YELLOW}[{timestamp}] ⚠️ 检测到过早的 Final Answer "
                f"（第 {self._call_count} 次 LLM 调用，最少需 {_MIN_CALLS_FOR_FINAL_ANSWER} 次），"
                f"已重定向为继续执行{RESET}"
            )
            sys.stdout.flush()
            return "Thought: I need to continue the pipeline. Let me proceed to the next step."

        # 查找第一个 Action: 的位置
        first_action = re.search(r'(^|\n)\s*Action\s*:', response)
        if not first_action:
            # 没有 Action，直接返回（纯 Thought 或 Final Answer）
            return response

        # 在第一个 Action: 之后查找下一个分隔符 (Action/FinalAnswer/Observation)
        search_from = first_action.start() + 1  # 跳过开头的 \n
        next_delimiter = re.search(
            r'\n\s*(Action|Final Answer|Observation)\s*:',
            response[search_from:]
        )

        # 截断到第一个 Action 之后、Action Input 内容结束之前
        # 同时包含 Observation: 作为分隔符，防止假观察值被包含进去
        if next_delimiter:
            # 尝试更精确地找到 Action Input 内容的末尾
            # 在 first_action 之后找 Action Input:
            rest_from_action = response[first_action.start():]
            ai_match = re.search(r'Action Input\s*:', rest_from_action)
            if ai_match:
                ai_content_start = first_action.start() + ai_match.end()
                # 在 Action Input 内容之后找下一个分隔符 (Action/FinalAnswer/Observation)
                after_ai = response[ai_content_start:]
                precise_delim = re.search(
                    r'\n\s*(Action|Final Answer|Observation)\s*:',
                    after_ai
                )
                if precise_delim:
                    cut_at = ai_content_start + precise_delim.start()
                else:
                    cut_at = search_from + next_delimiter.start()
            else:
                cut_at = search_from + next_delimiter.start()

            truncated = response[:cut_at].rstrip()

            remaining = response[cut_at:]
            omitted_actions = len(re.findall(r'(^|\n)\s*Action\s*:', remaining))
            has_final = bool(re.search(r'Final Answer', remaining))
            omitted_desc = []
            if omitted_actions > 0:
                omitted_desc.append(f"{omitted_actions} 个后续工具调用")
            if has_final:
                omitted_desc.append("Final Answer")
            desc = " + ".join(omitted_desc) if omitted_desc else "后续内容"

            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"\n{YELLOW}[{timestamp}] ⚠️ 检测到多步骤响应，已截断（省略 {desc}），等待真实工具执行结果{RESET}")
            sys.stdout.flush()
            return truncated

        return response

    def _sanitize_action_input(self, response: str) -> str:
        """
        清理 Action Input 块中 JSON 值之后的多余说明文字。
        模型有时在 {} 后追加中文解释，导致 CrewAI JSON 解析失败。
        本方法只保留合法的 JSON 值，截断后续非 JSON 内容。
        """
        ai_match = re.search(r'(Action\s*Input\s*:)\s*', response, re.IGNORECASE)
        if not ai_match:
            return response

        content_start = ai_match.end()
        content = response[content_start:].lstrip('\n ')

        # 找到 JSON 值的结束位置（支持 {} [] "string" null true false number）
        end_pos = self._find_json_end(content)
        if end_pos is None:
            return response

        json_part = content[:end_pos]
        # 重组：保留 Thought/Action 部分 + 清洁的 Action Input
        prefix = response[:content_start].rstrip()
        return prefix + '\n' + json_part

    def _find_json_end(self, text: str) -> int | None:
        """返回 text 开头第一个完整 JSON 值的结束位置（字符数），找不到返回 None。"""
        text = text.lstrip()
        if not text:
            return None

        # 字面量
        for literal in ('true', 'false', 'null'):
            if text.startswith(literal):
                return len(literal)

        # 数字（整数/浮点/负数）
        num_match = re.match(r'-?\d+(\.\d+)?([eE][+-]?\d+)?', text)
        if num_match:
            return num_match.end()

        # 字符串
        if text.startswith('"'):
            i, in_escape = 1, False
            while i < len(text):
                ch = text[i]
                if in_escape:
                    in_escape = False
                elif ch == '\\':
                    in_escape = True
                elif ch == '"':
                    return i + 1
                i += 1
            return None

        # 对象 {} 或数组 []
        if text[0] in ('{', '['):
            open_ch, close_ch = text[0], ('}' if text[0] == '{' else ']')
            depth, in_str, in_escape = 0, False, False
            for i, ch in enumerate(text):
                if in_escape:
                    in_escape = False
                    continue
                if ch == '\\' and in_str:
                    in_escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if not in_str:
                    if ch == open_ch:
                        depth += 1
                    elif ch == close_ch:
                        depth -= 1
                        if depth == 0:
                            return i + 1
            return None

        return None

    def _show_action_summary(self, response: str):
        """显示动作摘要"""
        # 提取 Action 和 Action Input
        action_match = re.search(r'Action:\s*(\w+)', response)
        if action_match:
            action = action_match.group(1)
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"\n{DIM}[{timestamp}]{RESET} {YELLOW}📋 即将执行: {BOLD}{action}{RESET}")
            sys.stdout.flush()
    
    def get_context_window_size(self) -> int:
        """返回上下文窗口大小"""
        return 8192
    
    def supports_stop_words(self) -> bool:
        """是否支持 stop words"""
        return True
    
    def get_call_count(self) -> int:
        """返回 LLM 调用次数"""
        return self._call_count


# ============================================================================
# 原有的 LLM_Callable 类
# ============================================================================

class LLM_Callable:
    def __init__(self,base_url,api_key,model_name):
        self.base_url=base_url
        self.api_key=api_key
        self.model_name=model_name
        self.client=openai.Client(
            base_url=self.base_url,
            api_key=self.api_key
        )
        
    def invoke(self,inputs):
        try:
            response=self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role":"user","content":inputs}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            print(e)
            traceback.print_exc()
            return ""
        
    def _callable(self,inputs):
        try:
            if type(inputs)==dict:
                inputs=inputs["inputs"]
            elif type(inputs)==str:
                inputs=inputs
            else:
                inputs=inputs.text
            response=self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role":"user","content":inputs if type(inputs)==str else inputs.text}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"调用失败:{str(e)}")


import subprocess
import traceback
import json

class Copilot_LLM_Callable:
    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name

    def invoke(self, inputs):
        try:
            return self._call_copilot_cli(inputs)
        except Exception as e:
            print(e)
            traceback.print_exc()
            return ""

    def _callable(self, inputs):
        try:
            if isinstance(inputs, dict):
                content = inputs.get("inputs", "")
            elif isinstance(inputs, str):
                content = inputs
            else:
                content = getattr(inputs, "text", "")

            return self._call_copilot_cli(content)
        except Exception as e:
            print(f"调用失败: {str(e)}")
            return ""

    def _call_copilot_cli(self, prompt: str) -> str:
        try:
            result = subprocess.run(
                [
                    "copilot",
                    "-p", prompt
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120
            )

            if result.returncode == 0:
                return result.stdout.strip()
            else:
                return f"Copilot 错误：{result.stderr}"

        except Exception as e:
            return f"Copilot 调用异常：{str(e)}"