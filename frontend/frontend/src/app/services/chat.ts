
import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

import {
  ExtractPdfResponse,
  ChatResponse
} from '../interfaces/common-interface';

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface UploadResponse {
  message: string;
  filename: string;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  ragDetails?: ChatResponse;
}

@Injectable({
  providedIn: 'root'
})
export class ChatService {

  private http = inject(HttpClient);

  private apiUrl = 'http://127.0.0.1:8000/chat';

  private uploadUrl = 'http://127.0.0.1:8000/upload-pdf';

  sendMessage(
    message: string,
    history: ChatMessage[]
  ): Observable<ChatResponse> {

    const requestBody = {
      message,
      history
    };

    return this.http.post<ChatResponse>(
      this.apiUrl,
      requestBody
    );
  }

  uploadPdf(file: File): Observable<UploadResponse> {

    const formData = new FormData();

    formData.append('file', file);

    return this.http.post<UploadResponse>(
      this.uploadUrl,
      formData
    );
  }

  extractPdf(filename: string): Observable<ExtractPdfResponse> {

    return this.http.post<ExtractPdfResponse>(
      'http://127.0.0.1:8000/extract-pdf',
      null,
      {
        params: { filename }
      }
    );
  }
}
