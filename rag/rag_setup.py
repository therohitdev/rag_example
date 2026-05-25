import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from .Articles import ARTICLES
from config.variables import setting

DB_PATH = "./chromaDB"

class AI_Response(BaseModel):
    answer: str = Field(description="The final answer to send back to the user.")
    confident: int = Field(description="A number between 1 and 5 rating your confidence. 1 means completely unconfident, 5 means fully confident.")
    escalate: bool = Field(description="Set to true if you cannot answer the query from the context and need a human. Otherwise false.")

os.environ["OPENAI_API_KEY"] = setting.API_KEY
embedding = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful chatbot. Your job is to answer the user's question using ONLY the external data source context provided below. 
    If you cannot find the answer in the context or don't understand the question, state that you are moving the request to a human and set escalate to true.
    
    Context from external source:
    {context}
    
    Also focus on question itself because some time users say hi and hello to start conversation. so that time no need to go on context. along with this user also ask sometimes I want to know system and depend. So in that case cases focus on user question.
    
    You must output your response matching the structural instructions below:
    {format_instructions}"""),
    ("user", "{question}")
])

parser = JsonOutputParser(pydantic_object=AI_Response)
partial_prompt = prompt.partial(format_instructions=parser.get_format_instructions())

def loadDocumentInDB():
    raw_documents = [Document(page_content=x) for x in ARTICLES]
    Chroma.from_documents(
        documents=raw_documents, 
        embedding=embedding,
        persist_directory=DB_PATH
    )

def getExistingVectorStore():
    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding
    )
    return vector_store.as_retriever(search_kwargs={"k": 3})

if not os.path.exists(DB_PATH):
    loadDocumentInDB()

def search_user_message(question):
    retriever = getExistingVectorStore()
    retriever_docs = retriever.invoke(question)
    
    context_str = "\n\n".join([doc.page_content for doc in retriever_docs])
    
    chain = partial_prompt | llm | parser
    
    return chain.invoke({"context": context_str, "question": question})