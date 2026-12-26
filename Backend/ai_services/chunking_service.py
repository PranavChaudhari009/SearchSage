from langchain_text_splitters import RecursiveCharacterTextSplitter

class ChunkingService:
    def __init__(
            self,
            chunk_size:int = 500,
            chunk_overlap:int = 100,
    ):

        if chunk_size <= 0:
            raise ValueError("chunking size must be grater than zero")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot e negative")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk overlap must be smaller than chunk size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap


        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_text(self,text:str) -> list[str]:
        if not text or not text.strip():
            return []


        chunks = self.splitter.split_text(text)

        return [
            chunk.strip()
            for chunk in chunks 
            if chunk.strip()
        ]    


