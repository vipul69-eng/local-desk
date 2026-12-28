#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#import <Speech/Speech.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Event codes sent to Rust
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

@interface LocalDeskVoiceController : NSObject <AVSpeechSynthesizerDelegate>
@property (nonatomic, strong) dispatch_queue_t audioQueue;
@property (nonatomic, strong) AVAudioEngine *audioEngine;
@property (nonatomic, strong) SFSpeechRecognizer *speechRecognizer;
@property (nonatomic, strong) SFSpeechAudioBufferRecognitionRequest *recognitionRequest;
@property (nonatomic, strong) SFSpeechRecognitionTask *recognitionTask;
@property (nonatomic, strong) dispatch_source_t silenceTimer;
@property (nonatomic, copy) NSString *latestTranscript;
@property (nonatomic, assign) uint64_t sessionGen;
@property (nonatomic, assign) BOOL isListening;
@property (nonatomic, assign) BOOL finalEmitted;
@property (nonatomic, assign) BOOL autoStopOnSilence;
@property (nonatomic, assign) CFAbsoluteTime sessionStartTime;
@property (nonatomic, assign) CFAbsoluteTime lastVoiceActivityTime;
@property (nonatomic, assign) CFAbsoluteTime lastLevelEmitTime;

@property (nonatomic, strong) AVSpeechSynthesizer *synthesizer;
@property (nonatomic, assign) NSInteger activeUtterances;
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
        _latestTranscript = @"";
        _sessionGen = 0;
        _isListening = NO;
        _finalEmitted = NO;
        _activeUtterances = 0;
    }
    return self;
}

- (void)ensureSynthesizerOnMain {
    if (!self.synthesizer) {
        self.synthesizer = [[AVSpeechSynthesizer alloc] init];
        self.synthesizer.delegate = self;
    }
}

- (void)teardownAudioLocked {
    if (self.silenceTimer) {
        dispatch_source_cancel(self.silenceTimer);
        self.silenceTimer = nil;
    }
    if (self.audioEngine) {
        @try {
            if (self.audioEngine.isRunning) {
                [self.audioEngine stop];
            }
            [self.audioEngine.inputNode removeTapOnBus:0];
        } @catch (NSException *exception) {
            (void)exception;
        }
    }
    if (self.recognitionRequest) {
        [self.recognitionRequest endAudio];
        self.recognitionRequest = nil;
    }
    if (self.recognitionTask) {
        [self.recognitionTask cancel];
        self.recognitionTask = nil;
    }
    self.isListening = NO;
}

- (BOOL)startListeningWithLocale:(NSString *)bcp47
               autoStopOnSilence:(BOOL)autoStop
                        outError:(NSString **)outError {
    // Stop any active TTS immediately for clean barge-in
    [self stopSpeaking];

    __block BOOL ok = NO;
    __block NSString *errMsg = nil;

    dispatch_sync(self.audioQueue, ^{
        [self teardownAudioLocked];

        self.sessionGen += 1;
        uint64_t myGen = self.sessionGen;
        self.latestTranscript = @"";
        self.finalEmitted = NO;
        self.autoStopOnSilence = autoStop;
        CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
        self.sessionStartTime = now;
        self.lastVoiceActivityTime = now;
        self.lastLevelEmitTime = 0.0;

        NSLocale *locale = [NSLocale localeWithLocaleIdentifier:bcp47];
        SFSpeechRecognizer *recognizer = [[SFSpeechRecognizer alloc] initWithLocale:locale];
        if (!recognizer || !recognizer.isAvailable) {
            recognizer = [[SFSpeechRecognizer alloc] init];
        }
        if (!recognizer || !recognizer.isAvailable) {
            errMsg = @"Speech recognition is currently unavailable on this Mac.";
            return;
        }
        self.speechRecognizer = recognizer;

        SFSpeechAudioBufferRecognitionRequest *request =
            [[SFSpeechAudioBufferRecognitionRequest alloc] init];
        request.shouldReportPartialResults = YES;
        if (recognizer.supportsOnDeviceRecognition) {
            request.requiresOnDeviceRecognition = YES;
        }
        if (@available(macOS 13.0, *)) {
            request.addsPunctuation = YES;
        }
        self.recognitionRequest = request;

        AVAudioEngine *engine = [[AVAudioEngine alloc] init];
        self.audioEngine = engine;

        AVAudioInputNode *inputNode = engine.inputNode;
        if (!inputNode) {
            errMsg = @"No microphone input device was found.";
            [self teardownAudioLocked];
            return;
        }

        AVAudioFormat *recordingFormat = [inputNode outputFormatForBus:0];
        if (!recordingFormat || recordingFormat.channelCount == 0 || recordingFormat.sampleRate <= 0.0) {
            errMsg = @"Microphone audio format is invalid or no input device is connected.";
            [self teardownAudioLocked];
            return;
        }

        __weak typeof(self) weakSelf = self;

        @try {
            [inputNode removeTapOnBus:0];
            [inputNode installTapOnBus:0
                            bufferSize:1024
                                format:recordingFormat
                                 block:^(AVAudioPCMBuffer * _Nonnull buffer, AVAudioTime * _Nonnull when) {
                (void)when;
                __strong typeof(weakSelf) strongSelf = weakSelf;
                if (!strongSelf) return;

                [request appendAudioPCMBuffer:buffer];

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

                if (rms > 0.014f) {
                    dispatch_async(strongSelf.audioQueue, ^{
                        if (strongSelf.sessionGen == myGen) {
                            strongSelf.lastVoiceActivityTime = tapNow;
                        }
                    });
                }

                if (tapNow - strongSelf.lastLevelEmitTime >= 0.06) {
                    strongSelf.lastLevelEmitTime = tapNow;
                    emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, normLevel);
                }
            }];

            [engine prepare];
            NSError *startErr = nil;
            if (![engine startAndReturnError:&startErr] || startErr) {
                errMsg = startErr.localizedDescription ?: @"Could not start microphone audio engine.";
                [self teardownAudioLocked];
                return;
            }
        } @catch (NSException *exception) {
            errMsg = exception.reason ?: @"Audio hardware exception while starting microphone.";
            [self teardownAudioLocked];
            return;
        }

        self.isListening = YES;

        self.recognitionTask = [recognizer recognitionTaskWithRequest:request
                                                        resultHandler:^(
                                                            SFSpeechRecognitionResult * _Nullable result,
                                                            NSError * _Nullable error
                                                        ) {
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (!strongSelf) return;

            dispatch_async(strongSelf.audioQueue, ^{
                if (strongSelf.sessionGen != myGen || strongSelf.finalEmitted) {
                    return;
                }

                if (result) {
                    NSString *text = result.bestTranscription.formattedString ?: @"";
                    NSString *trimmed = [text stringByTrimmingCharactersInSet:
                        [NSCharacterSet whitespaceAndNewlineCharacterSet]];

                    if (trimmed.length > 0 && ![trimmed isEqualToString:strongSelf.latestTranscript]) {
                        strongSelf.latestTranscript = trimmed;
                        strongSelf.lastVoiceActivityTime = CFAbsoluteTimeGetCurrent();
                        emit_voice_event(VOICE_EVENT_PARTIAL_TRANSCRIPT, trimmed, 0.0f);
                    }

                    if (result.isFinal) {
                        strongSelf.finalEmitted = YES;
                        NSString *finalText = strongSelf.latestTranscript ?: trimmed;
                        [strongSelf teardownAudioLocked];
                        emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);
                        emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, finalText, 0.0f);
                        return;
                    }
                }

                if (error) {
                    // If we already captured words (or hit normal end-of-stream), emit cleanly
                    strongSelf.finalEmitted = YES;
                    NSString *captured = strongSelf.latestTranscript ?: @"";
                    [strongSelf teardownAudioLocked];
                    emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);
                    if (captured.length > 0) {
                        emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, captured, 0.0f);
                    } else {
                        NSInteger code = error.code;
                        // Ignore benign cancellation / no-speech codes (216, 301, 1110)
                        if (code == 216 || code == 301 || code == 1110) {
                            emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, @"", 0.0f);
                        } else {
                            emit_voice_event(
                                VOICE_EVENT_ERROR,
                                error.localizedDescription ?: @"Speech recognition interrupted.",
                                0.0f
                            );
                        }
                    }
                }
            });
        }];

        // Silence auto-stop watcher (~1.45s of silence once at least one word was spoken)
        if (autoStop) {
            dispatch_source_t timer = dispatch_source_create(
                DISPATCH_SOURCE_TYPE_TIMER,
                0,
                0,
                self.audioQueue
            );
            dispatch_source_set_timer(
                timer,
                dispatch_time(DISPATCH_TIME_NOW, (int64_t)(250 * NSEC_PER_MSEC)),
                200 * NSEC_PER_MSEC,
                40 * NSEC_PER_MSEC
            );
            dispatch_source_set_event_handler(timer, ^{
                __strong typeof(weakSelf) strongSelf = weakSelf;
                if (!strongSelf || strongSelf.sessionGen != myGen || strongSelf.finalEmitted) {
                    return;
                }
                CFAbsoluteTime tNow = CFAbsoluteTimeGetCurrent();
                BOOL hasText = strongSelf.latestTranscript.length > 0;
                if (hasText && (tNow - strongSelf.lastVoiceActivityTime) >= 1.45) {
                    [strongSelf finalizeListeningLockedForGen:myGen];
                } else if (!hasText && (tNow - strongSelf.sessionStartTime) >= 12.0) {
                    // Timeout idle mic if user never spoke for 12s
                    [strongSelf finalizeListeningLockedForGen:myGen];
                }
            });
            self.silenceTimer = timer;
            dispatch_resume(timer);
        }

        ok = YES;
    });

    if (!ok && outError) {
        *outError = errMsg ?: @"Could not start voice capture.";
    }
    return ok;
}

- (void)finalizeListeningLockedForGen:(uint64_t)gen {
    if (self.sessionGen != gen || self.finalEmitted) {
        return;
    }
    if (self.silenceTimer) {
        dispatch_source_cancel(self.silenceTimer);
        self.silenceTimer = nil;
    }
    if (self.audioEngine) {
        @try {
            if (self.audioEngine.isRunning) {
                [self.audioEngine stop];
            }
            [self.audioEngine.inputNode removeTapOnBus:0];
        } @catch (NSException *exception) {
            (void)exception;
        }
    }
    if (self.recognitionRequest) {
        [self.recognitionRequest endAudio];
    }
    self.isListening = NO;
    emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);

    // Fallback finalize if SFSpeechRecognitionTask doesn't emit isFinal within 320ms
    __weak typeof(self) weakSelf = self;
    dispatch_after(
        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(320 * NSEC_PER_MSEC)),
        self.audioQueue,
        ^{
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (!strongSelf || strongSelf.sessionGen != gen || strongSelf.finalEmitted) {
                return;
            }
            strongSelf.finalEmitted = YES;
            NSString *finalText = strongSelf.latestTranscript ?: @"";
            [strongSelf teardownAudioLocked];
            emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, finalText, 0.0f);
        }
    );
}

- (void)stopListening {
    dispatch_async(self.audioQueue, ^{
        uint64_t gen = self.sessionGen;
        [self finalizeListeningLockedForGen:gen];
    });
}

- (void)cancelListening {
    dispatch_async(self.audioQueue, ^{
        self.sessionGen += 1;
        self.finalEmitted = YES;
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
        if (interrupt && self.synthesizer.isSpeaking) {
            [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
            self.activeUtterances = 0;
        }

        AVSpeechUtterance *utterance = [AVSpeechUtterance speechUtteranceWithString:trimmed];
        AVSpeechSynthesisVoice *voice = pick_best_tts_voice(bcp47);
        if (voice) {
            utterance.voice = voice;
        }

        float baseRate = AVSpeechUtteranceDefaultSpeechRate;
        float mult = (rateMultiplier > 0.25f && rateMultiplier < 2.2f) ? rateMultiplier : 1.0f;
        float mappedRate = baseRate * mult;
        if (mappedRate < AVSpeechUtteranceMinimumSpeechRate) {
            mappedRate = AVSpeechUtteranceMinimumSpeechRate;
        }
        if (mappedRate > AVSpeechUtteranceMaximumSpeechRate) {
            mappedRate = AVSpeechUtteranceMaximumSpeechRate;
        }
        utterance.rate = mappedRate;
        utterance.pitchMultiplier = 1.0f;
        utterance.postUtteranceDelay = 0.04;

        self.activeUtterances += 1;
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
        if (self.synthesizer && self.synthesizer.isSpeaking) {
            [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
        }
        if (self.activeUtterances > 0) {
            self.activeUtterances = 0;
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
    (void)utterance;
    emit_voice_event(VOICE_EVENT_TTS_STARTED, nil, 0.0f);
}

- (void)speechSynthesizer:(AVSpeechSynthesizer *)synthesizer
 didFinishSpeechUtterance:(AVSpeechUtterance *)utterance {
    (void)synthesizer;
    (void)utterance;
    if (self.activeUtterances > 0) {
        self.activeUtterances -= 1;
    }
    if (self.activeUtterances == 0 && !self.synthesizer.isSpeaking) {
        emit_voice_event(VOICE_EVENT_TTS_FINISHED, nil, 0.0f);
    }
}

- (void)speechSynthesizer:(AVSpeechSynthesizer *)synthesizer
 didCancelSpeechUtterance:(AVSpeechUtterance *)utterance {
    (void)synthesizer;
    (void)utterance;
    if (self.activeUtterances > 0) {
        self.activeUtterances -= 1;
    }
    if (self.activeUtterances == 0) {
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
    bool *out_on_device_available
) {
    @autoreleasepool {
        AVAuthorizationStatus micStatus =
            [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        if (micStatus == AVAuthorizationStatusNotDetermined && prompt_if_needed) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio
                                     completionHandler:^(BOOL granted) {
                (void)granted;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(
                sem,
                dispatch_time(DISPATCH_TIME_NOW, (int64_t)(30 * NSEC_PER_SEC))
            );
            micStatus = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        }

        SFSpeechRecognizerAuthorizationStatus speechStatus =
            [SFSpeechRecognizer authorizationStatus];
        if (speechStatus == SFSpeechRecognizerAuthorizationStatusNotDetermined && prompt_if_needed) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [SFSpeechRecognizer requestAuthorization:^(SFSpeechRecognizerAuthorizationStatus status) {
                (void)status;
                dispatch_semaphore_signal(sem);
            }];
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

        if (out_mic_ok) {
            *out_mic_ok = (micStatus == AVAuthorizationStatusAuthorized);
        }
        if (out_speech_ok) {
            *out_speech_ok = (speechStatus == SFSpeechRecognizerAuthorizationStatusAuthorized);
        }
        if (out_on_device_available) {
            *out_on_device_available = (probe != nil && probe.supportsOnDeviceRecognition);
        }
    }
}

bool macos_voice_open_settings(const char *kind_utf8) {
    @autoreleasepool {
        NSString *kind = kind_utf8 ? [[NSString stringWithUTF8String:kind_utf8] lowercaseString] : @"microphone";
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
    bool auto_stop_on_silence,
    char **out_error
) {
    if (out_error) *out_error = NULL;
    @autoreleasepool {
        NSString *bcp47 = map_language_to_bcp47(lang_utf8);
        NSString *errStr = nil;
        BOOL ok = [[LocalDeskVoiceController shared] startListeningWithLocale:bcp47
                                                            autoStopOnSilence:auto_stop_on_silence ? YES : NO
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
        [[LocalDeskVoiceController shared] stopListening];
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
