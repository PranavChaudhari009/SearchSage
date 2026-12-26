from typing import List

import torch
import numpy as np 

from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings


class EmbeddingService(Embeddings):

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384

    def __init__(
            self,
            model_name:str = MODEL_NAME,
            batch_size:int = 16,
            device:str |None = None,

    ):
        self.model_name = model_name
        self.batch_size = batch_size

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            
        )
        print(f"Embedding model loaded:{self.model_name}")
        print(f"Device: {self.device}")


    def embed_documents(
                self,
                texts:List[str],
        ) -> List[List[float]]:

            if not texts:
                return []

            if any(not text or not text.strip() for text in texts):
                raise ValueError("Documents cannot contain empty text")


            embedding = self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            return embedding.astype(np.float32).tolist()


    def embed_query(
                self,
                text:str,
        ) -> List[float]:


            if not text or not text.strip():
                raise ValueError("Query connot be empty")


            embedding = self.model.encode(
                text.strip(),
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            return embedding.astype(np.float32).tolist()

    def embed_text(self,text:str) -> List[float]:
            return self.embed_documents([text])[0]


    def embed_texts(
                self,
                texts:List[str],

        ) -> List[List[float]]:
            return self.embed_documents(texts)


        


            

            