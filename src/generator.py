from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

class ResponseGenerator:
    def __init__(self, model_name="phi3"):
        self.llm = OllamaLLM(model=model_name)
        self.template = """
        You are a precise technical assistant. Use the following context to answer the question.
        If the answer is not in the context, say that you don't know. DO NOT hallucinate.
        
        Context: {context}
        Question: {question}
        
        Answer (be concise and technical):
        """
        self.prompt = ChatPromptTemplate.from_template(self.template)

    def get_answer(self, context, question):
        formatted_prompt = self.prompt.format(context=context, question=question)
        return self.llm.invoke(formatted_prompt)