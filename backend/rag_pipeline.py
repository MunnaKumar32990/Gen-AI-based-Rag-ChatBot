"""
RAG Pipeline Module
Implements the core Retrieval Augmented Generation logic
Combines document retrieval with LLaMA 3 generation via Ollama
"""

import logging
from typing import Dict, List
import requests
import json

from backend.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    OLLAMA_MAX_TOKENS,
    OLLAMA_KEEP_ALIVE,
    TOP_K_RESULTS,
    PROMPTS_DIR,
)
from backend.vector_store import vector_store
from backend.schemas import ChatResponse, SourceDocument

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    RAG Pipeline for retrieval and generation
    Retrieves relevant documents and generates responses using LLaMA 3
    """
    
    NOT_FOUND_MESSAGE = "I could not find this information in the provided dataset."

    def __init__(self):
        """Initialize the RAG pipeline"""
        self.ollama_url = f"{OLLAMA_BASE_URL}/api/generate"
        self.model_name = OLLAMA_MODEL
        self.temperature = OLLAMA_TEMPERATURE
        self.max_tokens = OLLAMA_MAX_TOKENS
        self.keep_alive = OLLAMA_KEEP_ALIVE
        self.system_prompt = self._load_system_prompt()
    
    def _load_system_prompt(self) -> str:
        """Load the system prompt from file"""
        try:
            prompt_file = PROMPTS_DIR / "system_prompt.txt"
            if prompt_file.exists():
                with open(prompt_file, 'r', encoding='utf-8') as f:
                    return f.read().strip()
            else:
                logger.warning(f"System prompt file not found at {prompt_file}")
                return self._get_default_system_prompt()
        except Exception as e:
            logger.error(f"Error loading system prompt: {str(e)}")
            return self._get_default_system_prompt()
    
    def _get_default_system_prompt(self) -> str:
        """Get default system prompt if file is not found"""
        return (
            "You are a helpful college information assistant.\n\n"
            "RULES:\n"
            "1. Answer using only the retrieved context.\n"
            f'2. If the context does not contain the answer, say: "{self.NOT_FOUND_MESSAGE}"\n'
            "3. Do not invent facts or use outside general knowledge.\n"
            "4. Be concise, accurate, and direct.\n"
            "5. Do NOT mention source file names in your answer."
        )
    
    def _build_prompt(self, question: str, context: str) -> str:
        """
        Build the complete prompt for the LLM
        
        Args:
            question: User's question
            context: Retrieved context from documents
            
        Returns:
            Formatted prompt string
        """
        if "{context}" in self.system_prompt and "{question}" in self.system_prompt:
            return self.system_prompt.format(context=context, question=question)

        return (
            f"{self.system_prompt}\n\n"
            f"CONTEXT DOCUMENTS:\n{context}\n\n"
            f"USER QUESTION: {question}\n\n"
            f"ANSWER:"
        )
    
    def _call_ollama(self, prompt: str, model_name: str | None = None) -> str:
        """
        Call Ollama API to generate response
        
        Args:
            prompt: Complete prompt with context and question
            model_name: Optional model override
            
        Returns:
            Generated response from Ollama
        """
        active_model = model_name or self.model_name
        try:
            payload = {
                "model": active_model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                }
            }
            
            logger.info(f"Calling Ollama API with model: {active_model}")
            
            response = requests.post(
                self.ollama_url,
                json=payload,
                timeout=120  # 2 minute timeout for generation
            )
            
            response.raise_for_status()
            
            result = response.json()
            generated_text = result.get("response", "")
            
            logger.info("Successfully generated response from Ollama")
            
            return generated_text.strip()
            
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out")
            return "Error: Request timed out. Please try again."
        except requests.exceptions.ConnectionError:
            logger.error("Could not connect to Ollama. Make sure it's running.")
            return "Error: Could not connect to Ollama. Please ensure Ollama is running with 'ollama serve'."
        except Exception as e:
            logger.error(f"Error calling Ollama: {str(e)}")
            return f"Error generating response: {str(e)}"
    
    def check_ollama_health(self) -> bool:
        """
        Check if Ollama service is available
        
        Returns:
            True if Ollama is running, False otherwise
        """
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def list_available_models(self) -> List[str]:
        """Return model names available in the local Ollama instance."""
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            response.raise_for_status()
            models = response.json().get("models", [])
            return [m.get("name") for m in models if m.get("name")]
        except Exception:
            return [self.model_name]
    
    def generate_response(
        self,
        question: str,
        model_name: str | None = None,
        top_k: int = TOP_K_RESULTS,
        store=None,
    ) -> ChatResponse:
        """
        Generate response using RAG pipeline
        
        Args:
            question: User's question
            model_name: Optional Ollama model override
            top_k: Number of top chunks to retrieve
            store: Optional VectorStore/custom retriever override
            
        Returns:
            ChatResponse with answer and sources
        """
        logger.info(f"Processing question: '{question[:100]}...'")
        active_store = store or vector_store
        
        # Step 1: Retrieve relevant context
        context, sources = active_store.get_relevant_context(question, k=top_k)
        
        if not context:
            return ChatResponse(
                answer=self.NOT_FOUND_MESSAGE,
                sources=[],
                conversation_id=None
            )
        
        # Step 2: Build prompt
        prompt = self._build_prompt(question, context)
        
        # Step 3: Generate response
        answer = self._call_ollama(prompt, model_name=model_name)
        
        # Step 4: Format sources
        source_documents = [
            SourceDocument(
                content=src["content"][:300] + "..." if len(src["content"]) > 300 else src["content"],
                source=src["source"],
                relevance_score=src["relevance_score"]
            )
            for src in sources
        ]
        
        # Step 5: Return response
        return ChatResponse(
            answer=answer,
            sources=source_documents,
            conversation_id=None
        )


# Singleton instance
rag_pipeline = RAGPipeline()
