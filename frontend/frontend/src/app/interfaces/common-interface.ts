export interface UploadResponse {
  message: string;
  filename: string;
  saved_path?: string;
}

export interface ExtractPdfResponse {
  message: string;
  filename: string;
  total_pages: number;
  total_chunks: number;
  extracted_text: string;
  chunks: {
    chunk_id: number;
    page_number: number;
    text: string;
  }[];
}


export interface ChatSource {
  filename: string;
  page_number: number;
}

export interface RetrievedChunkDetail {
  filename: string;
  page_number: number;
  similarity_score: number;
}

export interface ChatResponse {
  reply: string;
  retrieved_chunks: number;
  sources: ChatSource[];
  unique_sources_count: number;
  relevance: string;
  retrieved_chunks_details: RetrievedChunkDetail[];
  original_question: string;
  rewritten_question: string;
  query_attempts: string[];
  retry_count: number;
}


export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  ragDetails?: ChatResponse;
}