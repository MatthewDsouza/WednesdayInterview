from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain.tools import tool
from langchain.agents import create_react_agent , AgentExecutor
from pinecone import Pinecone
from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
load_dotenv()

# Initialize Pinecone
pc = Pinecone()
index_name =  "website-data"
index = pc.Index(index_name)
llm = ChatOpenAI(model="gpt-4o-mini")

embeddings =  OpenAIEmbeddings(model="text-embedding-3-small")
webiste_memory = ConversationBufferMemory(
    memory_key="chat_history",  # key used internally
    return_messages=True        # return messages as list
)

website_rag_prompt_template= ChatPromptTemplate.from_template("""
You are website chatbot.
                                                                                                                          
You have access to the following tools:

{tools}

To use a tool, please use the following format:

```
Thought: Do I need to use a tool? Yes
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
```

When you have a response to say to the Human, or if you do not need to use a tool, you MUST use the format:

```
Thought: Do I need to use a tool? No
Final Answer: [your response here]
```

Begin!



Previous conversation history:
{chat_history}  
                                                                                                                           
New input: {input}
{agent_scratchpad}

""")

simple_rag_prompt = ChatPromptTemplate.from_template("""
You are an expert assistant. Use the retrieved knowledge to answer the question.

Context: {context}
Question: {question}
""")

@tool
def website_rag_tool(question):
    ''' use this tool for factual or knowledge base'''

    query_emmbedding = embeddings.embed_query(question)
    result = index.query(vector=query_emmbedding,top_k=5,include_metadata=True)
    print("Matched result is",result)
    context = '\n'.join([m["metadata"]["text"] for m in result["matches"]])
    
    return llm.invoke(simple_rag_prompt.format(context=context,question=question)).content

simple_greet_prompt = ChatPromptTemplate.from_template("""
You are a friendly assistant. Respond naturally to the user greeting.

Message: {message}
""")

@tool
def greeting_tool(message:str):
    """Use for greetings or casual conversation."""
    print("your message is", message)
    return llm.invoke(simple_greet_prompt.format(message=message)).content

rag_tools = [website_rag_tool,greeting_tool]



website_agent = create_react_agent(
    llm=llm,
    tools=rag_tools,
    prompt=website_rag_prompt_template
)
rag_agent_executor = AgentExecutor(agent=website_agent, tools=rag_tools, verbose=True,handle_parsing_errors=True,memory=webiste_memory)


while True:
    question = input("Enter your query: ")
    if question == "exit":
        break
    greeting_result=rag_agent_executor.invoke({"input": question})
    print("Anwser: ",greeting_result['output'])
