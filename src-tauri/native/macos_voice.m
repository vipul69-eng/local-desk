#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#import <Speech/Speech.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VOICE_EVENT_PARTIAL_TRANSCRIPT 1
#define VOICE_EVENT_FINAL_TRANSCRIPT   2
#define VOICE_EVENT_AUDIO_LEVEL        3
#define VOICE_EVENT_ERROR              4
#define VOICE_EVENT_TTS_STARTED        5
#define VOICE_EVENT_TTS_FINISHED       6

typedef void (*macos_voice_event_cb)(int event_type, const char *text_utf8, float level);

static macos_voice_event_cb g_voice_cb = NULL;

static void emit_voice_event(int event_type, NSString *text, float level) {
    macos_voice_event_cb cb = g_voice_cb;
    if (!cb) return;
    const char *utf8 = text ? [text UTF8String] : "";
    cb(event_type, utf8 ? utf8 : "", level);
}

static NSString *map_language_to_bcp47(const char *lang_utf8) {
    if (!lang_utf8 || strlen(lang_utf8) == 0) {
        return @"en-US";
    }
    NSString *raw = [[NSString stringWithUTF8String:lang_utf8] lowercaseString];
    if ([raw containsString:@"hin"] || [raw hasPrefix:@"hi"]) return @"hi-IN";
    if ([raw containsString:@"spa"] || [raw containsString:@"esp"] || [raw hasPrefix:@"es"]) return @"es-ES";
    if ([raw containsString:@"fre"] || [raw containsString:@"fra"] || [raw hasPrefix:@"fr"]) return @"fr-FR";
    if ([raw containsString:@"ger"] || [raw containsString:@"deu"] || [raw hasPrefix:@"de"]) return @"de-DE";
    return @"en-US";
}

static AVSpeechSynthesisVoice *pick_best_tts_voice(NSString *bcp47) {
    NSString *langPrefix = [[bcp47 componentsSeparatedByString:@"-"] firstObject] ?: @"en";
    AVSpeechSynthesisVoice *best = nil;
    NSInteger bestScore = -1;

    for (AVSpeechSynthesisVoice *v in [AVSpeechSynthesisVoice speechVoices]) {
        NSString *vLang = [v.language lowercaseString];
        BOOL exactLocale = [vLang isEqualToString:[bcp47 lowercaseString]];
        BOOL sameLang = [vLang hasPrefix:[langPrefix lowercaseString]];
        if (!exactLocale && !sameLang) continue;

        NSInteger score = (NSInteger)v.quality * 10 + (exactLocale ? 5 : 0);
        if (score > bestScore) {
            bestScore = score;
            best = v;
        }
    }

    if (!best) {
        best = [AVSpeechSynthesisVoice voiceWithLanguage:bcp47];
    }
    return best;
}

static int normalize_mic_status(AVAuthorizationStatus st) {
    switch (st) {
        case AVAuthorizationStatusAuthorized: return 3;
        case AVAuthorizationStatusDenied: return 2;
        case AVAuthorizationStatusRestricted: return 1;
        default: return 0;
    }
}

static int normalize_speech_status(SFSpeechRecognizerAuthorizationStatus st) {
    switch (st) {
        case SFSpeechRecognizerAuthorizationStatusAuthorized: return 3;
        case SFSpeechRecognizerAuthorizationStatusDenied: return 2;
        case SFSpeechRecognizerAuthorizationStatusRestricted: return 1;
        default: return 0;
    }
}

@interface LocalDeskVoiceController : NSObject <AVSpeechSynthesizerDelegate>
@property (nonatomic, strong) dispatch_queue_t audioQueue;
@property (nonatomic, strong) NSObject *tapLock;
@property (nonatomic, strong) AVAudioEngine *audioEngine;
@property (nonatomic, assign) BOOL voiceProcessingActive;
@property (nonatomic, strong) SFSpeechRecognizer *speechRecognizer;
@property (nonatomic, copy) NSString *currentLocaleId;
@property (nonatomic, strong) SFSpeechAudioBufferRecognitionRequest *recognitionRequest;
@property (nonatomic, strong) SFSpeechRecognitionTask *recognitionTask;
@property (nonatomic, strong) dispatch_source_t silenceTimer;
@property (nonatomic, copy) NSString *latestTranscript;
@property (nonatomic, assign) uint64_t engineGen;
@property (nonatomic, assign) uint64_t utteranceGen;
@property (nonatomic, assign) BOOL isListening;
@property (nonatomic, assign) BOOL continuousMode;
@property (nonatomic, assign) BOOL utteranceFinalized;
@property (nonatomic, assign) CFAbsoluteTime utteranceStartTime;
@property (nonatomic, assign) CFAbsoluteTime lastSpeechChangeTime;
@property (nonatomic, assign) CFAbsoluteTime lastAudioVoiceTime;
@property (nonatomic, assign) CFAbsoluteTime lastLevelEmitTime;

@property (nonatomic, strong) AVSpeechSynthesizer *synthesizer;
@property (nonatomic, strong) NSMutableSet<AVSpeechUtterance *> *activeUtteranceSet;
@property (nonatomic, assign) BOOL isSynthesizerSpeaking;
@end

@implementation LocalDeskVoiceController

+ (instancetype)shared {
    static LocalDeskVoiceController *instance = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        instance = [[LocalDeskVoiceController alloc] init];
    });
    return instance;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _audioQueue = dispatch_queue_create("com.localaidesk.voice", DISPATCH_QUEUE_SERIAL);
        _tapLock = [[NSObject alloc] init];
        _activeUtteranceSet = [NSMutableSet set];
        _latestTranscript = @"";
        _currentLocaleId = @"en-US";
        _engineGen = 0;
        _utteranceGen = 0;
        _isListening = NO;
        _continuousMode = NO;
        _utteranceFinalized = NO;
        _voiceProcessingActive = NO;
        _isSynthesizerSpeaking = NO;
    }
    return self;
}

- (void)ensureSynthesizerOnMain {
    if (!self.synthesizer) {
        self.synthesizer = [[AVSpeechSynthesizer alloc] init];
        self.synthesizer.delegate = self;
    }
}

- (void)detachCurrentUtteranceLocked {
    if (self.silenceTimer) {
        dispatch_source_cancel(self.silenceTimer);
        self.silenceTimer = nil;
    }
    SFSpeechAudioBufferRecognitionRequest *oldReq = nil;
    @synchronized(self.tapLock) {
        oldReq = self.recognitionRequest;
        self.recognitionRequest = nil;
    }
    if (oldReq) {
        [oldReq endAudio];
    }
    if (self.recognitionTask) {
        [self.recognitionTask cancel];
        self.recognitionTask = nil;
    }
}

- (void)teardownAudioLocked {
    self.engineGen += 1;
    self.utteranceGen += 1;
    self.utteranceFinalized = YES;
    [self detachCurrentUtteranceLocked];

    if (self.audioEngine) {
        @try {
            if (self.audioEngine.isRunning) {
                [self.audioEngine stop];
            }
            [self.audioEngine.inputNode removeTapOnBus:0];
        } @catch (NSException *exception) {
            (void)exception;
        }
        self.audioEngine = nil;
    }
    self.voiceProcessingActive = NO;
    self.isListening = NO;
    self.continuousMode = NO;
}

- (BOOL)tryStartAudioEngineWithVoiceProcessing:(BOOL)enableVp
                                      forGen:(uint64_t)myEngineGen
                                    outError:(NSString **)outError {
    AVAudioEngine *engine = [[AVAudioEngine alloc] init];
    AVAudioInputNode *inputNode = engine.inputNode;
    if (!inputNode) {
        if (outError) *outError = @"No microphone input device was found.";
        return NO;
    }

    BOOL vpEnabled = NO;
    if (enableVp) {
        if (@available(macOS 10.15, *)) {
            @try {
                NSError *vpErr = nil;
                if ([inputNode setVoiceProcessingEnabled:YES error:&vpErr] && !vpErr) {
                    vpEnabled = YES;
                }
            } @catch (NSException *exception) {
                (void)exception;
                vpEnabled = NO;
            }
        }
    }

    AVAudioFormat *busFormat = [inputNode outputFormatForBus:0];
    if (!busFormat || busFormat.channelCount == 0 || busFormat.sampleRate <= 0.0) {
        if (outError) *outError = @"Microphone audio format is unavailable.";
        return NO;
    }

    // Passing nil format when VoiceProcessingIO is active lets AVAudioEngine pick the native voice tap format
    AVAudioFormat *tapFormat = vpEnabled ? nil : busFormat;
    __weak typeof(self) weakSelf = self;

    @try {
        [inputNode removeTapOnBus:0];
        [inputNode installTapOnBus:0
                        bufferSize:1024
                            format:tapFormat
                             block:^(AVAudioPCMBuffer * _Nonnull buffer, AVAudioTime * _Nonnull when) {
            (void)when;
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (!strongSelf) return;

            SFSpeechAudioBufferRecognitionRequest *activeReq = nil;
            @synchronized(strongSelf.tapLock) {
                activeReq = strongSelf.recognitionRequest;
            }
            if (activeReq) {
                [activeReq appendAudioPCMBuffer:buffer];
            }

            AVAudioFrameCount frames = buffer.frameLength;
            if (frames == 0) return;

            double sumSq = 0.0;
            if (buffer.floatChannelData != NULL) {
                const float *samples = buffer.floatChannelData[0];
                for (AVAudioFrameCount i = 0; i < frames; i++) {
                    double s = (double)samples[i];
                    sumSq += s * s;
                }
            } else if (buffer.int16ChannelData != NULL) {
                const int16_t *samples = buffer.int16ChannelData[0];
                for (AVAudioFrameCount i = 0; i < frames; i++) {
                    double s = (double)samples[i] / 32768.0;
                    sumSq += s * s;
                }
            }

            float rms = (float)sqrt(sumSq / (double)frames);
            float normLevel = fminf(1.0f, rms * 8.5f);
            CFAbsoluteTime tapNow = CFAbsoluteTimeGetCurrent();

            // Raise RMS speech-hold threshold slightly if TTS is playing without hardware AEC
            float speechFloor =
                (strongSelf.isSynthesizerSpeaking && !strongSelf.voiceProcessingActive)
                    ? 0.032f
                    : 0.015f;

            if (rms > speechFloor) {
                dispatch_async(strongSelf.audioQueue, ^{
                    if (strongSelf.engineGen == myEngineGen) {
                        strongSelf.lastAudioVoiceTime = tapNow;
                    }
                });
            }

            if (tapNow - strongSelf.lastLevelEmitTime >= 0.055) {
                strongSelf.lastLevelEmitTime = tapNow;
                emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, normLevel);
            }
        }];

        [engine prepare];
        NSError *startErr = nil;
        if (![engine startAndReturnError:&startErr] || startErr) {
            [inputNode removeTapOnBus:0];
            if (outError) {
                *outError = startErr.localizedDescription ?: @"Could not start microphone audio engine.";
            }
            return NO;
        }
    } @catch (NSException *exception) {
        @try {
            [inputNode removeTapOnBus:0];
        } @catch (NSException * ignored) {
            (void)ignored;
        }
        if (outError) {
            *outError = exception.reason ?: @"Audio engine exception while starting microphone.";
        }
        return NO;
    }

    self.audioEngine = engine;
    self.voiceProcessingActive = vpEnabled;
    return YES;
}

- (BOOL)startNewRecognitionUtteranceLockedWithError:(NSString **)outError {
    [self detachCurrentUtteranceLocked];

    if (!self.speechRecognizer || !self.speechRecognizer.isAvailable) {
        if (outError) *outError = @"Speech recognition is currently unavailable on this Mac.";
        return NO;
    }

    self.utteranceGen += 1;
    uint64_t myEngineGen = self.engineGen;
    uint64_t myUtteranceGen = self.utteranceGen;
    self.latestTranscript = @"";
    self.utteranceFinalized = NO;

    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    self.utteranceStartTime = now;
    self.lastSpeechChangeTime = now;
    self.lastAudioVoiceTime = now;

    SFSpeechAudioBufferRecognitionRequest *request =
        [[SFSpeechAudioBufferRecognitionRequest alloc] init];
    request.shouldReportPartialResults = YES;
    if (self.speechRecognizer.supportsOnDeviceRecognition) {
        request.requiresOnDeviceRecognition = YES;
    }
    if (@available(macOS 13.0, *)) {
        request.addsPunctuation = YES;
    }

    @synchronized(self.tapLock) {
        self.recognitionRequest = request;
    }

    __weak typeof(self) weakSelf = self;

    self.recognitionTask = [self.speechRecognizer recognitionTaskWithRequest:request
                                                               resultHandler:^(
                                                                   SFSpeechRecognitionResult * _Nullable result,
                                                                   NSError * _Nullable error
                                                               ) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf) return;

        dispatch_async(strongSelf.audioQueue, ^{
            if (strongSelf.engineGen != myEngineGen ||
                strongSelf.utteranceGen != myUtteranceGen ||
                strongSelf.utteranceFinalized) {
                return;
            }

            if (result) {
                NSString *text = result.bestTranscription.formattedString ?: @"";
                NSString *trimmed = [text stringByTrimmingCharactersInSet:
                    [NSCharacterSet whitespaceAndNewlineCharacterSet]];

                if (trimmed.length > 0 && ![trimmed isEqualToString:strongSelf.latestTranscript]) {
                    strongSelf.latestTranscript = trimmed;
                    strongSelf.lastSpeechChangeTime = CFAbsoluteTimeGetCurrent();
                    emit_voice_event(VOICE_EVENT_PARTIAL_TRANSCRIPT, trimmed, 0.0f);
                }

                if (result.isFinal) {
                    NSString *finalText = strongSelf.latestTranscript.length > 0
                        ? strongSelf.latestTranscript
                        : trimmed;
                    [strongSelf completeUtteranceLockedForGen:myUtteranceGen
                                                    finalText:finalText];
                    return;
                }
            }

            if (error) {
                NSString *captured = strongSelf.latestTranscript ?: @"";
                if (captured.length > 0) {
                    [strongSelf completeUtteranceLockedForGen:myUtteranceGen
                                                    finalText:captured];
                    return;
                }

                NSInteger code = error.code;
                // Benign cancellation / idle / no-speech timeout codes
                if (code == 203 || code == 216 || code == 301 || code == 1110) {
                    if (strongSelf.continuousMode &&
                        strongSelf.audioEngine &&
                        strongSelf.audioEngine.isRunning) {
                        strongSelf.utteranceFinalized = YES;
                        [strongSelf detachCurrentUtteranceLocked];
                        dispatch_after(
                            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(120 * NSEC_PER_MSEC)),
                            strongSelf.audioQueue,
                            ^{
                                __strong typeof(weakSelf) innerSelf = weakSelf;
                                if (!innerSelf ||
                                    innerSelf.engineGen != myEngineGen ||
                                    !innerSelf.continuousMode ||
                                    !innerSelf.isListening) {
                                    return;
                                }
                                [innerSelf startNewRecognitionUtteranceLockedWithError:nil];
                            }
                        );
                    } else {
                        [strongSelf completeUtteranceLockedForGen:myUtteranceGen finalText:@""];
                    }
                } else {
                    [strongSelf teardownAudioLocked];
                    emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);
                    emit_voice_event(
                        VOICE_EVENT_ERROR,
                        error.localizedDescription ?: @"Speech recognition interrupted.",
                        0.0f
                    );
                }
            }
        });
    }];

    // Snappy conversational turn-end silence watcher
    dispatch_source_t timer = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_TIMER,
        0,
        0,
        self.audioQueue
    );
    dispatch_source_set_timer(
        timer,
        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(200 * NSEC_PER_MSEC)),
        150 * NSEC_PER_MSEC,
        30 * NSEC_PER_MSEC
    );
    dispatch_source_set_event_handler(timer, ^{
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf ||
            strongSelf.engineGen != myEngineGen ||
            strongSelf.utteranceGen != myUtteranceGen ||
            strongSelf.utteranceFinalized) {
            return;
        }

        CFAbsoluteTime tNow = CFAbsoluteTimeGetCurrent();
        BOOL hasText = strongSelf.latestTranscript.length > 0;

        if (hasText) {
            CFAbsoluteTime sinceWord = tNow - strongSelf.lastSpeechChangeTime;
            CFAbsoluteTime sinceVoice = tNow - strongSelf.lastAudioVoiceTime;
            // Commit after ~1.05s of quiet post-speech pause, or 1.85s after last word in noisy rooms
            if ((sinceWord >= 1.05 && sinceVoice >= 0.72) || sinceWord >= 1.85) {
                NSString *finalText = [strongSelf.latestTranscript copy] ?: @"";
                [strongSelf completeUtteranceLockedForGen:myUtteranceGen finalText:finalText];
            }
        } else if (strongSelf.continuousMode) {
            // Rotate idle recognition task every 45s so Apple's 60s task limit never interrupts a call
            if ((tNow - strongSelf.utteranceStartTime) >= 45.0) {
                strongSelf.utteranceFinalized = YES;
                [strongSelf startNewRecognitionUtteranceLockedWithError:nil];
            }
        } else if ((tNow - strongSelf.utteranceStartTime) >= 12.0) {
            [strongSelf completeUtteranceLockedForGen:myUtteranceGen finalText:@""];
        }
    });
    self.silenceTimer = timer;
    dispatch_resume(timer);

    return YES;
}

- (void)completeUtteranceLockedForGen:(uint64_t)uGen finalText:(NSString *)finalText {
    if (self.utteranceGen != uGen || self.utteranceFinalized) {
        return;
    }
    self.utteranceFinalized = YES;
    NSString *cleanText = [finalText stringByTrimmingCharactersInSet:
        [NSCharacterSet whitespaceAndNewlineCharacterSet]] ?: @"";

    if (self.continuousMode && self.audioEngine && self.audioEngine.isRunning) {
        [self detachCurrentUtteranceLocked];
        if (cleanText.length > 0) {
            emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, cleanText, 0.0f);
        }
        // Immediately spin up the next utterance recognizer on the warm AVAudioEngine
        [self startNewRecognitionUtteranceLockedWithError:nil];
    } else {
        [self teardownAudioLocked];
        emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);
        emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, cleanText, 0.0f);
    }
}

- (BOOL)startListeningWithLocale:(NSString *)bcp47
                  continuousMode:(BOOL)continuous
                    interruptTts:(BOOL)interruptTts
                        outError:(NSString **)outError {
    if (interruptTts) {
        [self stopSpeaking];
    }

    __block BOOL ok = NO;
    __block NSString *errMsg = nil;

    dispatch_sync(self.audioQueue, ^{
        // If engine is already running for the same locale, just update continuous flag & ensure active task
        if (self.isListening &&
            self.audioEngine &&
            self.audioEngine.isRunning &&
            [self.currentLocaleId isEqualToString:bcp47]) {
            self.continuousMode = continuous;
            if (!self.recognitionTask || self.utteranceFinalized) {
                ok = [self startNewRecognitionUtteranceLockedWithError:&errMsg];
            } else {
                ok = YES;
            }
            return;
        }

        [self teardownAudioLocked];

        NSLocale *locale = [NSLocale localeWithLocaleIdentifier:bcp47];
        SFSpeechRecognizer *recognizer = [[SFSpeechRecognizer alloc] initWithLocale:locale];
        if (!recognizer || !recognizer.isAvailable) {
            recognizer = [[SFSpeechRecognizer alloc] init];
        }
        if (!recognizer || !recognizer.isAvailable) {
            errMsg = @"Speech recognition is currently unavailable (check Dictation in macOS Keyboard settings).";
            return;
        }

        self.speechRecognizer = recognizer;
        self.currentLocaleId = bcp47;
        self.continuousMode = continuous;
        self.engineGen += 1;
        uint64_t myEngineGen = self.engineGen;
        self.lastLevelEmitTime = 0.0;

        // Try hardware Acoustic Echo Cancellation first; fall back cleanly for external audio interfaces
        NSString *engineErr = nil;
        BOOL started = [self tryStartAudioEngineWithVoiceProcessing:YES
                                                             forGen:myEngineGen
                                                           outError:&engineErr];
        if (!started) {
            engineErr = nil;
            started = [self tryStartAudioEngineWithVoiceProcessing:NO
                                                            forGen:myEngineGen
                                                          outError:&engineErr];
        }
        if (!started) {
            errMsg = engineErr ?: @"Could not start microphone audio engine.";
            [self teardownAudioLocked];
            return;
        }

        self.isListening = YES;
        if (![self startNewRecognitionUtteranceLockedWithError:&errMsg]) {
            [self teardownAudioLocked];
            return;
        }

        ok = YES;
    });

    if (!ok && outError) {
        *outError = errMsg ?: @"Could not start voice capture.";
    }
    return ok;
}

- (void)commitCurrentUtteranceNow {
    dispatch_async(self.audioQueue, ^{
        if (!self.isListening || self.utteranceFinalized) {
            return;
        }
        uint64_t uGen = self.utteranceGen;
        if (self.silenceTimer) {
            dispatch_source_cancel(self.silenceTimer);
            self.silenceTimer = nil;
        }

        SFSpeechAudioBufferRecognitionRequest *finishingReq = nil;
        @synchronized(self.tapLock) {
            finishingReq = self.recognitionRequest;
            self.recognitionRequest = nil;
        }
        if (finishingReq) {
            [finishingReq endAudio];
        }

        __weak typeof(self) weakSelf = self;
        dispatch_after(
            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(180 * NSEC_PER_MSEC)),
            self.audioQueue,
            ^{
                __strong typeof(weakSelf) strongSelf = weakSelf;
                if (!strongSelf || strongSelf.utteranceGen != uGen || strongSelf.utteranceFinalized) {
                    return;
                }
                NSString *finalText = [strongSelf.latestTranscript copy] ?: @"";
                [strongSelf completeUtteranceLockedForGen:uGen finalText:finalText];
            }
        );
    });
}

- (void)cancelListening {
    dispatch_async(self.audioQueue, ^{
        self.latestTranscript = @"";
        [self teardownAudioLocked];
        emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);
    });
}

- (void)speakText:(NSString *)text
           locale:(NSString *)bcp47
        interrupt:(BOOL)interrupt
   rateMultiplier:(float)rateMultiplier {
    NSString *trimmed = [text stringByTrimmingCharactersInSet:
        [NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (trimmed.length == 0) return;

    dispatch_block_t block = ^{
        [self ensureSynthesizerOnMain];
        if (interrupt) {
            [self.activeUtteranceSet removeAllObjects];
            if (self.synthesizer.isSpeaking) {
                [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
            }
        }

        AVSpeechUtterance *utterance = [AVSpeechUtterance speechUtteranceWithString:trimmed];
        AVSpeechSynthesisVoice *voice = pick_best_tts_voice(bcp47);
        if (voice) {
            utterance.voice = voice;
        }

        float baseRate = AVSpeechUtteranceDefaultSpeechRate;
        float mult = (rateMultiplier > 0.25f && rateMultiplier < 2.2f) ? rateMultiplier : 1.03f;
        float mappedRate = baseRate * mult;
        if (mappedRate < AVSpeechUtteranceMinimumSpeechRate) {
            mappedRate = AVSpeechUtteranceMinimumSpeechRate;
        }
        if (mappedRate > AVSpeechUtteranceMaximumSpeechRate) {
            mappedRate = AVSpeechUtteranceMaximumSpeechRate;
        }
        utterance.rate = mappedRate;
        utterance.pitchMultiplier = 1.0f;
        utterance.postUtteranceDelay = 0.02;

        [self.activeUtteranceSet addObject:utterance];
        self.isSynthesizerSpeaking = YES;
        [self.synthesizer speakUtterance:utterance];
    };

    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_async(dispatch_get_main_queue(), block);
    }
}

- (void)stopSpeaking {
    dispatch_block_t block = ^{
        BOOL hadActive = (self.activeUtteranceSet.count > 0) ||
                         (self.synthesizer && self.synthesizer.isSpeaking) ||
                         self.isSynthesizerSpeaking;
        [self.activeUtteranceSet removeAllObjects];
        self.isSynthesizerSpeaking = NO;
        if (self.synthesizer && self.synthesizer.isSpeaking) {
            [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
        }
        if (hadActive) {
            emit_voice_event(VOICE_EVENT_TTS_FINISHED, nil, 0.0f);
        }
    };

    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_async(dispatch_get_main_queue(), block);
    }
}

// ---------------- AVSpeechSynthesizerDelegate ----------------

- (void)speechSynthesizer:(AVSpeechSynthesizer *)synthesizer
  didStartSpeechUtterance:(AVSpeechUtterance *)utterance {
    (void)synthesizer;
    if (![self.activeUtteranceSet containsObject:utterance]) {
        return;
    }
    self.isSynthesizerSpeaking = YES;
    emit_voice_event(VOICE_EVENT_TTS_STARTED, nil, 0.0f);
}

- (void)speechSynthesizer:(AVSpeechSynthesizer *)synthesizer
 didFinishSpeechUtterance:(AVSpeechUtterance *)utterance {
    (void)synthesizer;
    if (![self.activeUtteranceSet containsObject:utterance]) {
        return;
    }
    [self.activeUtteranceSet removeObject:utterance];
    if (self.activeUtteranceSet.count == 0) {
        self.isSynthesizerSpeaking = NO;
        emit_voice_event(VOICE_EVENT_TTS_FINISHED, nil, 0.0f);
    }
}

- (void)speechSynthesizer:(AVSpeechSynthesizer *)synthesizer
 didCancelSpeechUtterance:(AVSpeechUtterance *)utterance {
    (void)synthesizer;
    if (![self.activeUtteranceSet containsObject:utterance]) {
        return;
    }
    [self.activeUtteranceSet removeObject:utterance];
    if (self.activeUtteranceSet.count == 0) {
        self.isSynthesizerSpeaking = NO;
        emit_voice_event(VOICE_EVENT_TTS_FINISHED, nil, 0.0f);
    }
}

@end

// ---------------- C FFI ENTRY POINTS ----------------

void macos_voice_set_callback(macos_voice_event_cb cb) {
    g_voice_cb = cb;
}

void macos_voice_check_status(
    bool prompt_if_needed,
    bool *out_mic_ok,
    bool *out_speech_ok,
    bool *out_on_device_available,
    int *out_mic_auth_code,
    int *out_speech_auth_code
) {
    @autoreleasepool {
        BOOL onMain = [NSThread isMainThread];

        AVAuthorizationStatus micStatus =
            [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        if (micStatus == AVAuthorizationStatusNotDetermined && prompt_if_needed && !onMain) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            dispatch_async(dispatch_get_main_queue(), ^{
                [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio
                                         completionHandler:^(BOOL granted) {
                    (void)granted;
                    dispatch_semaphore_signal(sem);
                }];
            });
            dispatch_semaphore_wait(
                sem,
                dispatch_time(DISPATCH_TIME_NOW, (int64_t)(30 * NSEC_PER_SEC))
            );
            micStatus = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        }

        SFSpeechRecognizerAuthorizationStatus speechStatus =
            [SFSpeechRecognizer authorizationStatus];
        if (speechStatus == SFSpeechRecognizerAuthorizationStatusNotDetermined &&
            prompt_if_needed &&
            !onMain) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            dispatch_async(dispatch_get_main_queue(), ^{
                [SFSpeechRecognizer requestAuthorization:^(SFSpeechRecognizerAuthorizationStatus status) {
                    (void)status;
                    dispatch_semaphore_signal(sem);
                }];
            });
            dispatch_semaphore_wait(
                sem,
                dispatch_time(DISPATCH_TIME_NOW, (int64_t)(30 * NSEC_PER_SEC))
            );
            speechStatus = [SFSpeechRecognizer authorizationStatus];
        }

        SFSpeechRecognizer *probe =
            [[SFSpeechRecognizer alloc] initWithLocale:[NSLocale localeWithLocaleIdentifier:@"en-US"]];
        if (!probe) {
            probe = [[SFSpeechRecognizer alloc] init];
        }

        if (out_mic_ok) *out_mic_ok = (micStatus == AVAuthorizationStatusAuthorized);
        if (out_speech_ok) *out_speech_ok = (speechStatus == SFSpeechRecognizerAuthorizationStatusAuthorized);
        if (out_on_device_available) {
            *out_on_device_available = (probe != nil && probe.supportsOnDeviceRecognition);
        }
        if (out_mic_auth_code) *out_mic_auth_code = normalize_mic_status(micStatus);
        if (out_speech_auth_code) *out_speech_auth_code = normalize_speech_status(speechStatus);
    }
}

bool macos_voice_open_settings(const char *kind_utf8) {
    @autoreleasepool {
        NSString *kind = kind_utf8
            ? [[NSString stringWithUTF8String:kind_utf8] lowercaseString]
            : @"microphone";
        NSString *urlStr =
            @"x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";
        if ([kind containsString:@"speech"]) {
            urlStr =
                @"x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition";
        }
        NSURL *url = [NSURL URLWithString:urlStr];
        if (!url) return false;

        __block BOOL opened = NO;
        if ([NSThread isMainThread]) {
            opened = [[NSWorkspace sharedWorkspace] openURL:url];
        } else {
            dispatch_sync(dispatch_get_main_queue(), ^{
                opened = [[NSWorkspace sharedWorkspace] openURL:url];
            });
        }
        return opened ? true : false;
    }
}

bool macos_voice_start_listening(
    const char *lang_utf8,
    bool continuous_mode,
    bool interrupt_tts,
    char **out_error
) {
    if (out_error) *out_error = NULL;
    @autoreleasepool {
        NSString *bcp47 = map_language_to_bcp47(lang_utf8);
        NSString *errStr = nil;
        BOOL ok = [[LocalDeskVoiceController shared] startListeningWithLocale:bcp47
                                                               continuousMode:continuous_mode ? YES : NO
                                                                 interruptTts:interrupt_tts ? YES : NO
                                                                     outError:&errStr];
        if (!ok && out_error && errStr) {
            const char *u = [errStr UTF8String];
            if (u) *out_error = strdup(u);
        }
        return ok ? true : false;
    }
}

void macos_voice_stop_listening(void) {
    @autoreleasepool {
        [[LocalDeskVoiceController shared] commitCurrentUtteranceNow];
    }
}

void macos_voice_cancel_listening(void) {
    @autoreleasepool {
        [[LocalDeskVoiceController shared] cancelListening];
    }
}

void macos_voice_speak(
    const char *text_utf8,
    const char *lang_utf8,
    bool interrupt,
    float rate_multiplier
) {
    if (!text_utf8) return;
    @autoreleasepool {
        NSString *text = [NSString stringWithUTF8String:text_utf8];
        if (!text || text.length == 0) return;
        NSString *bcp47 = map_language_to_bcp47(lang_utf8);
        [[LocalDeskVoiceController shared] speakText:text
                                              locale:bcp47
                                           interrupt:interrupt ? YES : NO
                                      rateMultiplier:rate_multiplier];
    }
}

void macos_voice_stop_speaking(void) {
    @autoreleasepool {
        [[LocalDeskVoiceController shared] stopSpeaking];
    }
}

void macos_voice_free_string(char *ptr) {
    if (ptr) free(ptr);
}
