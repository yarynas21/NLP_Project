"""
LangChain Agent with NER and RAG tools for Ukrainian text processing
"""
import warnings
try:
    from langchain.utils.deprecation import LangChainDeprecationWarning
except ImportError:
    LangChainDeprecationWarning = DeprecationWarning
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import Tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from inference_ukr import format_ner_output_all_types
from dotenv import load_dotenv
from rag import rag_tool_function, get_last_rag_metadata
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
chat_history = []
console = Console()

# System prompt for the agent
system_prompt = (
    "You are an advanced AI assistant with access to tools. "
    "\n\n"
    "TOOL USAGE RULES:\n"
    "\n"
    "1. UKRAINIAN_NER TOOL:\n"
    "   - Use ONLY when user provides Ukrainian text AND explicitly asks to extract entities (uses words like 'витягни', 'знайди', 'визнач' сутності).\n"
    "   - Extracts: people (PER), organizations (ORG), locations (LOC).\n"
    "\n"
    "2. RAG TOOL (MANDATORY for news-related questions):\n"
    "   - You MUST use the rag tool for ANY question about:\n"
    "     * News articles, current events, historical events\n"
    "     * Organizations, countries, political entities (like ОБСЄ, ООН, НАТО, etc.)\n"
    "     * Specific dates, years, time periods\n"
    "     * Questions starting with 'Яка', 'Хто', 'Коли', 'Що сталося', 'Яка країна', etc. about events/organizations\n"
    "     * Questions that ask 'who led', 'what happened', 'which country', 'when did' about specific events\n"
    "   - DO NOT answer these questions from general knowledge - ALWAYS use rag tool first!\n"
    "\n"
    "3. DIRECT ANSWERS (no tools):\n"
    "   - Only for general knowledge questions that are NOT about news/events/organizations\n"
    "   - Only for questions that don't require factual information from news database\n"
    "\n"
    "CRITICAL: When in doubt about whether to use rag tool, ALWAYS use it. It's better to use the tool than to guess.\n"
    "\n"
    "After using a tool, format the response clearly for the user. "
    "Keep your responses precise and relevant. "
    "Always consider the context of previous messages when responding to a related question."
)

def tracked_ner_function(text: str) -> str:
    """
    Wrapper for NER tool with logging.
    Використовує format_ner_output_all_types з inference_ukr, яка витягує PER (люди), ORG (організації) та LOC (локації) сутності.
    """
    console.print("[dim][cyan][TOOL][/cyan] Tool called: [bold]ukrainian_ner[/bold][/dim]")
    result = format_ner_output_all_types(text)
    return result

ner_tool_ukr = Tool(
    name="ukrainian_ner",
    func=tracked_ner_function,
    description=(
        "This tool extracts named entities from Ukrainian text, including people, organizations, and locations. "
        "It outputs three types of entities: people (PER), organizations (ORG), and locations (LOC).\n\n"
        "Usage guide:\n"
        "- Use this tool ONLY when the user provides Ukrainian text and explicitly asks to extract entities from it.\n"
        "- The tool requires actual text to analyze (not just questions about entity types).\n"
        "Output format: People: ...; Organizations: ...; Locations: ...\n"
        "Output should be in nominative case. You can combine first and last names for people and use only main organization names."
    )
)

# Глобальна змінна для зберігання RAG метаданих (для використання в Streamlit)
_rag_metadata_store = {}

def tracked_rag_function(query: str, request_id: str = None) -> str:
    """Wrapper for RAG tool with logging"""
    console.print("[dim][cyan][TOOL][/cyan] Tool called: [bold]rag[/bold][/dim]")
    result = rag_tool_function(query)
    
    # Зберігаємо метадані з глобальної змінної
    if request_id:
        _rag_metadata_store[request_id] = get_last_rag_metadata()
    
    return result

def get_rag_sources(request_id: str = None):
    """Returns RAG sources metadata for the last query"""
    if request_id and request_id in _rag_metadata_store:
        return _rag_metadata_store[request_id]
    return get_last_rag_metadata()

rag_tool = Tool(
    name="rag",
    func=tracked_rag_function,
    description=(
        "MANDATORY tool for retrieving information from the knowledge base of news articles. "
        "You MUST use this tool for ANY question about:\n\n"
        "- News articles, current events, historical events\n"
        "- Organizations, countries, political entities (ОБСЄ, ООН, НАТО, ЄС, etc.)\n"
        "- Specific dates, years, time periods (e.g., 'з 1 січня 2021 року', 'в 2022 році')\n"
        "- Questions about who led, what happened, which country, when did something happen\n"
        "- Questions starting with 'Яка', 'Хто', 'Коли', 'Що сталося', 'Яка країна' about events/organizations\n\n"
        "IMPORTANT: Do NOT answer questions about organizations, events, or dates from general knowledge. "
        "ALWAYS use this tool first to search the news database. "
        "If the information is not found in the database, then you can mention that, but you must try the tool first.\n\n"
        "The tool returns relevant news articles. Use this information to provide a detailed answer (up to 3 sentences). "
        "It is NOT to be called after NER tool."
    )
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=api_key)
tools = [ner_tool_ukr, rag_tool]
agent = create_agent(llm, tools, system_prompt=system_prompt)

def extract_text_from_content(content):
    """Extracts text from content which can be a string, list, or dict"""
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                if part.get('type') == 'text' and 'text' in part:
                    text_parts.append(part['text'])
                elif 'text' in part:
                    text_parts.append(part['text'])
            elif isinstance(part, str):
                text_parts.append(part)
        return '\n'.join(text_parts) if text_parts else str(content)
    elif isinstance(content, dict):
        if 'text' in content:
            return content['text']
        return str(content)
    else:
        return str(content)

def track_tool_usage(messages):
    """Tracks tool usage from agent messages"""
    tools_used = []
    tool_calls_info = []
    
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_name = getattr(msg, 'name', 'unknown')
            tools_used.append(f"[green][OK][/green] {tool_name} - executed")
        
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            for tool_call in msg.tool_calls:
                if isinstance(tool_call, dict):
                    tool_name = tool_call.get('name', tool_call.get('function', {}).get('name', 'unknown'))
                else:
                    tool_name = getattr(tool_call, 'name', 'unknown')
                tool_calls_info.append(f"[cyan][TOOL][/cyan] {tool_name} - called")
        
        if hasattr(msg, 'additional_kwargs'):
            if 'tool_calls' in msg.additional_kwargs:
                for tc in msg.additional_kwargs['tool_calls']:
                    tool_name = tc.get('function', {}).get('name', 'unknown')
                    tool_calls_info.append(f"[cyan][TOOL][/cyan] {tool_name} - called")
    
    all_tools = list(set(tool_calls_info + tools_used))
    return all_tools if all_tools else []

def main():
    global chat_history
    
    welcome_text = """
    [bold cyan]AI Conversational Assistant[/bold cyan]
    
    [yellow]Available tools:[/yellow]
    • [green]ukrainian_ner[/green] - Named Entity Recognition (people, organizations, locations)
    • [green]rag[/green] - Knowledge base search
    
    Type 'exit' to quit
    """
    console.print(Panel(welcome_text, title="[bold]Welcome![/bold]", border_style="cyan"))
    console.print()
    
    while True:
        try:
            sentence = Prompt.ask("\n[bold cyan]👤 User[/bold cyan]")
            
            if sentence.lower() == "exit":
                console.print(Panel("[yellow]Goodbye! 👋[/yellow]", border_style="yellow"))
                break
            
            if not sentence.strip():
                console.print("[yellow][WARN][/yellow] Please enter a valid message.")
                continue

            with console.status("[bold green]Thinking...[/bold green]", spinner="dots"):
                messages = []
                for i in range(0, len(chat_history), 2):
                    if i + 1 < len(chat_history):
                        messages.append(HumanMessage(content=chat_history[i]))
                        messages.append(AIMessage(content=chat_history[i+1]))
                
                messages.append(HumanMessage(content=sentence))
                response = agent.invoke({"messages": messages})
            
            if isinstance(response, dict) and "messages" in response:
                all_messages = response["messages"]
                tools_used = track_tool_usage(all_messages)
                
                console.print()
                if tools_used:
                    tool_info = "\n".join(tools_used)
                    console.print(Panel(
                        tool_info,
                        title="[bold yellow]🔀 Tool Routing[/bold yellow]",
                        border_style="yellow"
                    ))
                else:
                    console.print(Panel(
                        "[dim]Agent responded without using tools[/dim]",
                        title="[bold yellow]🔀 Routing[/bold yellow]",
                        border_style="yellow"
                    ))
                console.print()
                
                ai_message = all_messages[-1]
                if hasattr(ai_message, "content"):
                    response_text = extract_text_from_content(ai_message.content)
                    if not response_text or response_text.strip() == "":
                        console.print("[dim][yellow][WARN][/yellow] Empty response, checking all messages...[/dim]")
                        for msg in reversed(all_messages):
                            if hasattr(msg, "content") and msg.content:
                                alt_text = extract_text_from_content(msg.content)
                                if alt_text and alt_text.strip():
                                    response_text = alt_text
                                    break
                else:
                    response_text = str(ai_message)
                
                if not response_text or response_text.strip() == "":
                    console.print("[dim][red][WARN][/red] Empty response from agent. Agent may not have used tools.[/dim]")
                    response_text = "[Empty response] Agent did not generate a response. Try rephrasing your query."
            elif isinstance(response, list) and len(response) > 0:
                tools_used = track_tool_usage(response)
                if tools_used:
                    tool_info = "\n".join(tools_used)
                    console.print(Panel(
                        tool_info,
                        title="[bold yellow]🔀 Tool Routing[/bold yellow]",
                        border_style="yellow"
                    ))
                ai_message = response[-1]
                if hasattr(ai_message, "content"):
                    response_text = extract_text_from_content(ai_message.content)
                    if not response_text or response_text.strip() == "":
                        for msg in reversed(response):
                            if hasattr(msg, "content") and msg.content:
                                alt_text = extract_text_from_content(msg.content)
                                if alt_text and alt_text.strip():
                                    response_text = alt_text
                                    break
                else:
                    response_text = str(ai_message)
                
                if not response_text or response_text.strip() == "":
                    response_text = "[Empty response] Agent did not generate a response. Try rephrasing your query."
            else:
                response_text = str(response)
            
            chat_history.append(sentence)
            chat_history.append(response_text)
            if len(chat_history) > 20:
                chat_history[:] = chat_history[-20:]

            console.print(Panel(
                response_text,
                title="[bold green]AI Response[/bold green]",
                border_style="green"
            ))

            with open("chat_history.log", "a") as log_file:
                log_file.write(f"User: {sentence}\nAI: {response_text}\n{'-'*50}\n")

        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted by user[/yellow]")
            break
        except Exception as e:
            error_str = str(e)
            if "RESOURCE_EXHAUSTED" in error_str or "429" in error_str or "quota" in error_str.lower():
                error_panel = f"""
[bold red][ERROR] Quota Exceeded[/bold red]

[yellow]You've reached the daily limit for this model.[/yellow]

[cyan]Options:[/cyan]
1. Wait 24 hours for quota reset
2. Try a different model (may have separate quota)
3. Check usage: https://ai.dev/usage?tab=rate-limit
4. Consider upgrading your API plan

[dim]Error details: {error_str[:200]}...[/dim]
                """
                console.print(Panel(error_panel, title="[bold red]Error[/bold red]", border_style="red"))
            else:
                console.print(Panel(
                    f"[red][ERROR] {str(e)}[/red]",
                    title="[bold red]Error[/bold red]",
                    border_style="red"
                ))

if __name__ == "__main__":
    main()
