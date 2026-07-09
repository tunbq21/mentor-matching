import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

load_dotenv()  # reads GOOGLE_API_KEY from .env

class Output(BaseModel):
    text: str

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash')
try:
    res = llm.with_structured_output(Output).invoke('Hello')
    print('gemini-2.5-flash SUCCESS:', res)
except Exception as e:
    print('gemini-2.5-flash ERROR:', e)
