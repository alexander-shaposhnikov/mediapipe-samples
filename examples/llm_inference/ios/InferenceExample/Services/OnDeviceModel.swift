// Copyright 2024 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import Foundation
import MediaPipeTasksGenAI
import MediaPipeTasksGenAIC
import Darwin


struct ThreadCounter {
    static func currentThreadCount() -> Int {
        var threads: thread_act_array_t?
        var threadCount: mach_msg_type_number_t = 0
        
        let result = task_threads(mach_task_self_, &threads, &threadCount)
        
        if result == KERN_SUCCESS {
            // We must deallocate the memory the kernel gave us to avoid a leak
            if let threads = threads {
                let size = vm_size_t(Int(threadCount) * MemoryLayout<thread_t>.stride)
                vm_deallocate(mach_task_self_, vm_address_t(UInt(bitPattern: threads)), size)
            }
            return Int(threadCount)
        }
        return 0
    }
}

/// Represents the LLM that will be used for inference.  It manages a MediaPipe `LlmInference` under the hood.
struct OnDeviceModel {
  /// MediaPipe LlmInference.
  private(set) var inference: LlmInference

  let maxTokens = 1024
  let decdodeTokenOffset = 256
  let threadCount: Int

  let modelCategory: Model

  init(model: Model) throws {
    modelCategory = model
    let options = LlmInference.Options(modelPath: try model.modelPath)
    options.maxTokens = maxTokens
      
    let baselineThreads = ThreadCounter.currentThreadCount()
      
    inference = try LlmInference(options: options)
    
      
    let currentThreads = ThreadCounter.currentThreadCount()
    let delta = currentThreads - baselineThreads
    
    self.threadCount = max(delta, 0)
  }
}

/// Represents a chat session using an instance of `OnDeviceModel`.  It manages a MediaPipe
/// `LlmInference.Session` under the hood and passes all response generation queries to the session.
final class Chat {
  /// The on device model using which this chat session was created.
  private let model: OnDeviceModel

  /// MediaPipe session managed by the current instance.
  private var session: LlmInference.Session
    
  func countTokens(text: String) throws -> Int {
          return try session.sizeInTokens(text: text)
  }

  init(model: OnDeviceModel) throws {
    self.model = model

    let options = LlmInference.Session.Options()
    options.topk = model.modelCategory.topK
    options.topp = model.modelCategory.topP
    options.temperature = model.modelCategory.temperature

    session = try LlmInference.Session(llmInference: model.inference, options: options)
  }

  /// Sends a streaming response generation query to the underlying MediaPipe
  /// `LlmInference.Session`.
  /// - Parameters:
  ///   - text: Query to the underlying LLM.
  /// - Returns: An async throwing stream that contains the partial responses from the LLM.
  /// - Throws: A MediaPipe `GenAiInferenceError` if the query cannot be added to the current
  /// session.
  func sendMessage(_ text: String) async throws -> AsyncThrowingStream<String, any Error> {
    try session.addQueryChunk(inputText: text)
    let resultStream = session.generateResponseAsync()
    return resultStream
  }

  /// Estimates remaining token count that can be processed by the model.
  /// - Parameters:
  ///   - prompt: User prompt.
  ///   - history: Concatenated conversation history.
  ///   - historyCount: No: of messages in the history.
  /// - Returns: The remaining token count.
  /// - Throws: A MediaPipe `GenAiInferenceError` if the token count cannot be estimated.
  func estimateTokensRemaining(prompt: String, history: String, historyCount: Int) -> Int? {
    let context = "\(history)\(prompt)"
    guard !context.isEmpty else {
      return -1
    }

    do {
      let messagesTokenCount = try session.sizeInTokens(text: context)
      let approximateControlTokensCount = historyCount * 3
      return max(
        0,
        model.maxTokens - model.decdodeTokenOffset - messagesTokenCount
          - approximateControlTokensCount)
    } catch {
      return nil
    }
  }
}
