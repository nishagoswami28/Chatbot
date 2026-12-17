
import {
  Component,
  ChangeDetectorRef
} from '@angular/core';

import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';

import {
  ChatMessage,
  ChatService,
  UploadResponse
} from '../../services/chat';

import {
  ExtractPdfResponse,
  ChatResponse,
  ChatSource,
  RetrievedChunkDetail
} from '../../interfaces/common-interface';

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './chat.html',
  styleUrl: './chat.css'
})
export class Chat {

  // =====================================
  // CHAT PROPERTIES
  // =====================================

  userMessage: string = '';

  messages: ChatMessage[] = [];

  isLoading: boolean = false;


  // =====================================
  // RAG RESPONSE PROPERTIES
  // =====================================

  ragResponse: ChatResponse | null = null;

  retrievedChunks: number = 0;

  sources: ChatSource[] = [];

  retrievedChunksDetails: RetrievedChunkDetail[] = [];

  relevance: string = '';

  originalQuestion: string = '';

  rewrittenQuestion: string = '';

  queryAttempts: string[] = [];

  retryCount: number = 0;


  // =====================================
  // PDF PROPERTIES
  // =====================================

  selectedFile: File | null = null;

  isUploading: boolean = false;

  isProcessing: boolean = false;

  uploadStatus: string = '';

  chunkStatus: string = '';

  chunkCount: number = 0;

  extractedText: string = '';

  extractedChunks: {
    chunk_id: number;
    page_number: number;
    text: string;
  }[] = [];

  showExtractedText: boolean = false;


  // =====================================
  // CONSTRUCTOR
  // =====================================

  constructor(
    private chatService: ChatService,
    private cdr: ChangeDetectorRef
  ) {}


  // =====================================
  // SEND CHAT MESSAGE
  // =====================================

  sendMessage(): void {

    const message = this.userMessage.trim();

    if (!message || this.isLoading) {
      return;
    }

    // Add user message
    this.messages.push({
      role: 'user',
      content: message
    });

    this.userMessage = '';

    this.isLoading = true;

    // Reset latest RAG metadata
    this.ragResponse = null;
    this.retrievedChunks = 0;
    this.sources = [];
    this.retrievedChunksDetails = [];
    this.relevance = '';
    this.originalQuestion = '';
    this.rewrittenQuestion = '';
    this.queryAttempts = [];
    this.retryCount = 0;

    // Prepare conversation history
    const history: ChatMessage[] = this.messages
      .slice(0, -1)
      .map(msg => ({
        role: msg.role,
        content: msg.content
      }));

    // Call chat API
    this.chatService.sendMessage(message, history).subscribe({

      next: (response: ChatResponse) => {

        console.log('Chat response:', response);

        // Store complete RAG response
        this.ragResponse = response;

        this.retrievedChunks =
          response.retrieved_chunks ?? 0;

        this.sources =
          response.sources ?? [];

        this.retrievedChunksDetails =
          response.retrieved_chunks_details ?? [];

        this.relevance =
          response.relevance ?? '';

        this.originalQuestion =
          response.original_question ?? message;

        this.rewrittenQuestion =
          response.rewritten_question ?? '';

        this.queryAttempts =
          response.query_attempts ?? [];

        this.retryCount =
          response.retry_count ?? 0;

        // Add assistant message with its own RAG metadata
        this.messages.push({
          role: 'assistant',
          content: response.reply,
          ragDetails: response
        });

        this.isLoading = false;

        console.log('RAG metadata:', {
          retrievedChunks: this.retrievedChunks,
          sources: this.sources,
          chunkDetails: this.retrievedChunksDetails,
          relevance: this.relevance,
          queryAttempts: this.queryAttempts,
          retryCount: this.retryCount
        });

        this.cdr.detectChanges();

      },

      error: (error) => {

        console.error('Chat API error:', error);

        this.messages.push({
          role: 'assistant',
          content: 'Sorry, something went wrong. Please try again.'
        });

        this.isLoading = false;

        this.cdr.detectChanges();

      }

    });

  }


  // =====================================
  // CLEAR CHAT
  // =====================================

  clearChat(): void {

    this.messages = [];

    this.userMessage = '';

    this.ragResponse = null;
    this.retrievedChunks = 0;
    this.sources = [];
    this.retrievedChunksDetails = [];
    this.relevance = '';
    this.originalQuestion = '';
    this.rewrittenQuestion = '';
    this.queryAttempts = [];
    this.retryCount = 0;

    this.cdr.detectChanges();

  }


  // =====================================
  // SELECT PDF FILE
  // =====================================

  onFileSelected(event: Event): void {

    const input = event.target as HTMLInputElement;

    const file = input.files?.[0];

    this.uploadStatus = '';

    this.chunkStatus = '';

    if (!file) {

      this.selectedFile = null;

      return;

    }

    // Validate PDF extension
    if (!file.name.toLowerCase().endsWith('.pdf')) {

      this.uploadStatus = 'Please select a PDF file.';

      this.selectedFile = null;

      input.value = '';

      return;

    }

    // Validate file size
    if (file.size > 10 * 1024 * 1024) {

      this.uploadStatus = 'PDF size must be less than 10 MB.';

      this.selectedFile = null;

      input.value = '';

      return;

    }

    this.selectedFile = file;

    // Reset previous PDF results
    this.extractedText = '';

    this.extractedChunks = [];

    this.chunkCount = 0;

    this.showExtractedText = false;

    this.uploadStatus = 'PDF selected successfully.';

    console.log('Selected PDF:', file.name);

    this.cdr.detectChanges();

  }


  // =====================================
  // PROCESS PDF
  // =====================================

  processPdf(): void {

    if (!this.selectedFile) {

      this.uploadStatus = 'Please select a PDF file first.';

      return;

    }

    if (this.isUploading || this.isProcessing) {
      return;
    }

    this.uploadPdf();

  }


  // =====================================
  // UPLOAD PDF API
  // =====================================

  uploadPdf(): void {

    if (!this.selectedFile) {
      return;
    }

    this.isUploading = true;

    this.uploadStatus = 'Uploading PDF...';

    this.chunkStatus = '';

    console.log('Starting PDF upload...');

    this.cdr.detectChanges();

    this.chatService.uploadPdf(this.selectedFile).subscribe({

      next: (response: UploadResponse) => {

        console.log('PDF upload response:', response);

        this.isUploading = false;

        this.uploadStatus = 'PDF uploaded successfully!';

        this.cdr.detectChanges();

        // Call PDF extraction API
        this.extractPdf(response.filename);

      },

      error: (error) => {

        console.error('PDF upload error:', error);

        this.isUploading = false;

        this.uploadStatus =
          error.error?.detail || 'PDF upload failed.';

        this.cdr.detectChanges();

      }

    });

  }


  // =====================================
  // EXTRACT PDF TEXT AND CREATE CHUNKS
  // =====================================

  extractPdf(filename: string): void {

    console.log('Extract PDF method called:', filename);

    this.isProcessing = true;

    this.chunkStatus =
      'Extracting PDF text and creating chunks...';

    this.cdr.detectChanges();

    this.chatService.extractPdf(filename).subscribe({

      next: (response: ExtractPdfResponse) => {

        console.log('PDF extraction response:', response);

        if (!response) {

          console.error('Empty API response received.');

          this.isProcessing = false;

          this.chunkStatus =
            'Empty response received from backend.';

          this.cdr.detectChanges();

          return;

        }

        if (!Array.isArray(response.chunks)) {

          console.error('Chunks array is missing:', response);

          this.isProcessing = false;

          this.chunkStatus =
            'Chunks array not found in API response.';

          this.cdr.detectChanges();

          return;

        }

        this.extractedText =
          response.extracted_text || '';

        this.extractedChunks =
          response.chunks;

        this.chunkCount =
          response.total_chunks ?? response.chunks.length;

        this.showExtractedText = true;

        this.isProcessing = false;

        this.chunkStatus =
          `PDF processed successfully! ${this.chunkCount} chunks created.`;

        console.log('FINAL COMPONENT STATE:', {
          showExtractedText: this.showExtractedText,
          chunkCount: this.chunkCount,
          chunksLength: this.extractedChunks.length,
          extractedTextLength: this.extractedText.length
        });

        console.log(
          'FIRST CHUNK:',
          this.extractedChunks[0]
        );

        console.log(
          'ALL CHUNKS:',
          this.extractedChunks
        );

        this.cdr.detectChanges();

      },

      error: (error) => {

        console.error('PDF extraction error:', error);

        this.isProcessing = false;

        this.chunkStatus =
          error.error?.detail || 'PDF extraction failed.';

        this.cdr.detectChanges();

      }

    });

  }

}
