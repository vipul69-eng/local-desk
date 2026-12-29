#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#import <Speech/Speech.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VOICE_EVENT_PARTIAL_TRANSCRIPT 1
#define VOICE_EVENT_FINAL_TRANSCRIPT   2
#define VOICE_EVENT_AUDIO_LEVEL        3
#define VOICE_EVENT_ERROR              4
#define VOICE_EVENT_TTS_STARTED        5
#define VOICE_EVENT_TTS_FINISHED       6
#define VOICE_EVENT_BARGE_IN           7

typedef void (*macos_voice_event_cb)(int event_type, const char *text_utf8, float level);

static macos_voice_event_cb g_voice_cb = NULL;

static void emit_voice_event(int event_type, NSString *text, float level) {
    macos_voice_event_cb cb = g_voice_cb;
    if (!cb) return;
    const char *utf8 = text ? [text UTF8String] : "";
    cb(event_type, utf8 ? utf8 : "", level);
}

static void run_on_main_sync(dispatch_block_t block) {
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_sync(dispatch_get_main_queue(), block);
    }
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

static SFSpeechRecognizer *create_best_recognizer(NSString *requestedBcp47) {
    NSString *reqPrefix =
        [[[requestedBcp47 componentsSeparatedByString:@"-"] firstObject] lowercaseString] ?: @"en";

    SFSpeechRecognizer *systemDefault = [[SFSpeechRecognizer alloc] init];
    if (systemDefault && systemDefault.isAvailable) {
        NSString *sysLang = [systemDefault.locale.languageCode lowercaseString] ?: @"";
        if ([sysLang isEqualToString:reqPrefix]) {
            return systemDefault;
        }
    }

    NSLocale *currentLocale = [NSLocale currentLocale];
    if (currentLocale &&
        [[currentLocale.languageCode lowercaseString] isEqualToString:reqPrefix]) {
        SFSpeechRecognizer *curRec = [[SFSpeechRecognizer alloc] initWithLocale:currentLocale];
        if (curRec && curRec.isAvailable) {
            return curRec;
        }
    }

    SFSpeechRecognizer *explicitRec = [[SFSpeechRecognizer alloc]
        initWithLocale:[NSLocale localeWithLocaleIdentifier:requestedBcp47]];
    if (explicitRec && explicitRec.isAvailable) {
        return explicitRec;
    }

    return systemDefault;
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
@property (nonatomic, strong) NSObject *tapLock;
@property (nonatomic, strong) AVAudioEngine *audioEngine;
@property (nonatomic, assign) BOOL voiceProcessingActive;
@property (nonatomic, strong) SFSpeechRecognizer *speechRecognizer;
@property (nonatomic, copy) NSString *currentLocaleId;
@property (nonatomic, strong) SFSpeechAudioBufferRecognitionRequest *recognitionRequest;
@property (nonatomic, strong) SFSpeechRecognitionTask *recognitionTask;
@property (nonatomic, strong) dispatch_source_t silenceTimer;
@property (nonatomic, copy) dispatch_block_t pendingPostTtsFlushBlock;
@property (nonatomic, copy) NSString *latestTranscript;
@property (nonatomic, assign) uint64_t engineGen;
@property (nonatomic, assign) uint64_t utteranceGen;
@property (nonatomic, assign) NSInteger consecutiveFailures;
@property (nonatomic, assign) NSInteger voiceOnsetFrames;
@property (nonatomic, assign) float ttsBleedRms;
@property (nonatomic, assign) BOOL isListening;
@property (nonatomic, assign) BOOL continuousMode;
@property (nonatomic, assign) BOOL utteranceFinalized;
@property (nonatomic, assign) BOOL utteranceTouchedTts;
@property (nonatomic, assign) BOOL bargeInUnlockedCurrentUtterance;
@property (nonatomic, assign) CFAbsoluteTime ttsTailUntil;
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
        _tapLock = [[NSObject alloc] init];
        _activeUtteranceSet = [NSMutableSet set];
        _latestTranscript = @"";
        _currentLocaleId = @"en-US";
        _engineGen = 0;
        _utteranceGen = 0;
        _consecutiveFailures = 0;
        _voiceOnsetFrames = 0;
        _ttsBleedRms = 0.006f;
        _voiceProcessingActive = NO;
        _isListening = NO;
        _continuousMode = NO;
        _utteranceFinalized = NO;
        _utteranceTouchedTts = NO;
        _bargeInUnlockedCurrentUtterance = NO;
        _ttsTailUntil = 0.0;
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

- (void)cancelPendingPostTtsFlushOnMain {
    if (self.pendingPostTtsFlushBlock) {
        dispatch_block_cancel(self.pendingPostTtsFlushBlock);
        self.pendingPostTtsFlushBlock = nil;
    }
}

- (void)detachCurrentUtteranceOnMain {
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

- (void)teardownAudioOnMain {
    [self cancelPendingPostTtsFlushOnMain];
    self.engineGen += 1;
    self.utteranceGen += 1;
    self.utteranceFinalized = YES;
    self.utteranceTouchedTts = NO;
    self.bargeInUnlockedCurrentUtterance = NO;
    self.voiceOnsetFrames = 0;
    [self detachCurrentUtteranceOnMain];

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

- (BOOL)startAudioEngineOnMainForGen:(uint64_t)myEngineGen
               enableVoiceProcessing:(BOOL)enableVp
                            outError:(NSString **)outError {
    AVAudioEngine *engine = [[AVAudioEngine alloc] init];
    AVAudioInputNode *inputNode = engine.inputNode;
    if (!inputNode) {
        if (outError) *outError = @"No microphone input device was found.";
        return NO;
    }

    BOOL vpActive = NO;
    if (enableVp) {
        if (@available(macOS 10.15, *)) {
            @try {
                NSError *vpErr = nil;
                if ([inputNode setVoiceProcessingEnabled:YES error:&vpErr] && !vpErr) {
                    vpActive = YES;
                }
            } @catch (NSException *exception) {
                (void)exception;
                vpActive = NO;
            }
        }
    }

    AVAudioFormat *hwFormat = [inputNode outputFormatForBus:0];
    if (!hwFormat || hwFormat.channelCount == 0 || hwFormat.sampleRate <= 0.0) {
        if (outError) *outError = @"Microphone audio format is invalid or disconnected.";
        return NO;
    }

    // Use nil tap format when VoiceProcessingIO is active so CoreAudio picks the native VPIO tap format,
    // then always copy channel 0 into a clean 1-channel Float32 PCM buffer for SFSpeechRecognizer.
    AVAudioFormat *tapFormat = vpActive ? nil : hwFormat;
    __block AVAudioFormat *cachedMonoFormat = nil;
    __block double cachedSampleRate = 0.0;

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

            double sr = buffer.format.sampleRate;
            if (!cachedMonoFormat || fabs(sr - cachedSampleRate) > 1.0) {
                cachedSampleRate = sr;
                cachedMonoFormat = [[AVAudioFormat alloc]
                    initStandardFormatWithSampleRate:sr
                                            channels:1];
            }

            // Always normalize VPIO / multi-channel / int16 buffers into clean 1-ch Float32 PCM
            AVAudioPCMBuffer *speechBuffer = buffer;
            if ((vpActive || buffer.format.channelCount > 1 || buffer.floatChannelData == NULL) &&
                cachedMonoFormat) {
                AVAudioPCMBuffer *monoBuf = [[AVAudioPCMBuffer alloc]
                    initWithPCMFormat:cachedMonoFormat
                        frameCapacity:frames];
                if (monoBuf) {
                    monoBuf.frameLength = frames;
                    float *dst = monoBuf.floatChannelData[0];
                    if (buffer.floatChannelData != NULL) {
                        memcpy(dst, buffer.floatChannelData[0], (size_t)frames * sizeof(float));
                        speechBuffer = monoBuf;
                    } else if (buffer.int16ChannelData != NULL) {
                        const int16_t *src = buffer.int16ChannelData[0];
                        for (AVAudioFrameCount i = 0; i < frames; i++) {
                            dst[i] = (float)src[i] / 32768.0f;
                        }
                        speechBuffer = monoBuf;
                    }
                }
            }

            SFSpeechAudioBufferRecognitionRequest *activeReq = nil;
            @synchronized(strongSelf.tapLock) {
                activeReq = strongSelf.recognitionRequest;
            }
            if (activeReq) {
                [activeReq appendAudioPCMBuffer:speechBuffer];
            }

            float rms = (float)sqrt(sumSq / (double)frames);
            CFAbsoluteTime tapNow = CFAbsoluteTimeGetCurrent();
            BOOL inTtsOutput =
                strongSelf.isSynthesizerSpeaking || (tapNow < strongSelf.ttsTailUntil);

            if (inTtsOutput && !strongSelf.bargeInUnlockedCurrentUtterance) {
                // Track residual post-AEC speaker bleed baseline
                if (rms < strongSelf.ttsBleedRms * 1.9f) {
                    float updated = strongSelf.ttsBleedRms * 0.90f + rms * 0.10f;
                    strongSelf.ttsBleedRms = fmaxf(0.002f, fminf(0.028f, updated));
                }

                // Fast acoustic voice-onset barge-in when hardware AEC is cancelling the speakers
                if (vpActive && rms > fmaxf(0.045f, strongSelf.ttsBleedRms * 3.5f)) {
                    strongSelf.voiceOnsetFrames += 1;
                    if (strongSelf.voiceOnsetFrames >= 5) {
                        strongSelf.voiceOnsetFrames = 0;
                        dispatch_async(dispatch_get_main_queue(), ^{
                            if (strongSelf.engineGen == myEngineGen &&
                                strongSelf.isSynthesizerSpeaking &&
                                !strongSelf.bargeInUnlockedCurrentUtterance) {
                                strongSelf.lastAudioVoiceTime = tapNow;
                                [strongSelf stopSpeakingForBargeIn:YES];
                                emit_voice_event(VOICE_EVENT_BARGE_IN, nil, 0.0f);
                            }
                        });
                    }
                } else {
                    strongSelf.voiceOnsetFrames = 0;
                }
            } else {
                strongSelf.voiceOnsetFrames = 0;
            }

            float speechFloor = (inTtsOutput && !vpActive) ? 0.028f : 0.013f;
            if (rms > speechFloor) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (strongSelf.engineGen == myEngineGen) {
                        strongSelf.lastAudioVoiceTime = tapNow;
                    }
                });
            }

            if (tapNow - strongSelf.lastLevelEmitTime >= 0.055) {
                strongSelf.lastLevelEmitTime = tapNow;
                float reportedLevel =
                    (inTtsOutput && !strongSelf.bargeInUnlockedCurrentUtterance)
                        ? 0.0f
                        : fminf(1.0f, rms * 8.5f);
                emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, reportedLevel);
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
        } @catch (NSException *ignored) {
            (void)ignored;
        }
        if (outError) {
            *outError = exception.reason ?: @"Audio hardware exception while starting microphone.";
        }
        return NO;
    }

    self.audioEngine = engine;
    self.voiceProcessingActive = vpActive;
    self.ttsBleedRms = 0.006f;
    self.voiceOnsetFrames = 0;
    return YES;
}

- (void)rebuildEngineWithoutVoiceProcessingOnMain {
    BOOL wasContinuous = self.continuousMode;
    [self detachCurrentUtteranceOnMain];
    if (self.audioEngine) {
        @try {
            if (self.audioEngine.isRunning) [self.audioEngine stop];
            [self.audioEngine.inputNode removeTapOnBus:0];
        } @catch (NSException *ignored) {
            (void)ignored;
        }
        self.audioEngine = nil;
    }
    self.voiceProcessingActive = NO;
    self.engineGen += 1;
    uint64_t newGen = self.engineGen;
    NSString *err = nil;
    if ([self startAudioEngineOnMainForGen:newGen enableVoiceProcessing:NO outError:&err]) {
        self.isListening = YES;
        self.continuousMode = wasContinuous;
        [self startNewRecognitionUtteranceOnMainWithError:nil];
    } else {
        [self teardownAudioOnMain];
        emit_voice_event(VOICE_EVENT_ERROR, err ?: @"Could not restart microphone.", 0.0f);
    }
}

- (BOOL)startNewRecognitionUtteranceOnMainWithError:(NSString **)outError {
    [self detachCurrentUtteranceOnMain];

    if (!self.speechRecognizer || !self.speechRecognizer.isAvailable) {
        if (outError) {
            *outError = @"Speech recognition is unavailable. Enable Dictation in System Settings > Keyboard.";
        }
        return NO;
    }

    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    self.utteranceGen += 1;
    uint64_t myEngineGen = self.engineGen;
    uint64_t myUtteranceGen = self.utteranceGen;
    self.latestTranscript = @"";
    self.utteranceFinalized = NO;
    self.utteranceTouchedTts = self.isSynthesizerSpeaking || (now < self.ttsTailUntil);
    self.bargeInUnlockedCurrentUtterance = NO;

    self.utteranceStartTime = now;
    self.lastSpeechChangeTime = now;
    self.lastAudioVoiceTime = now;

    SFSpeechAudioBufferRecognitionRequest *request =
        [[SFSpeechAudioBufferRecognitionRequest alloc] init];
    request.shouldReportPartialResults = YES;
    request.requiresOnDeviceRecognition = NO;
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

        dispatch_async(dispatch_get_main_queue(), ^{
            if (strongSelf.engineGen != myEngineGen ||
                strongSelf.utteranceGen != myUtteranceGen ||
                strongSelf.utteranceFinalized) {
                return;
            }

            if (result) {
                strongSelf.consecutiveFailures = 0;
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
                    [strongSelf completeUtteranceOnMainForGen:myUtteranceGen
                                                    finalText:finalText];
                    return;
                }
            }

            if (error) {
                NSString *captured = strongSelf.latestTranscript ?: @"";
                if (captured.length > 0) {
                    strongSelf.consecutiveFailures = 0;
                    [strongSelf completeUtteranceOnMainForGen:myUtteranceGen
                                                    finalText:captured];
                    return;
                }

                NSInteger code = error.code;
                if (code == 1110 || code == 216 || code == 301) {
                    if (strongSelf.continuousMode &&
                        strongSelf.audioEngine &&
                        strongSelf.audioEngine.isRunning) {
                        strongSelf.utteranceFinalized = YES;
                        [strongSelf detachCurrentUtteranceOnMain];
                        dispatch_after(
                            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(90 * NSEC_PER_MSEC)),
                            dispatch_get_main_queue(),
                            ^{
                                __strong typeof(weakSelf) innerSelf = weakSelf;
                                if (!innerSelf ||
                                    innerSelf.engineGen != myEngineGen ||
                                    !innerSelf.continuousMode ||
                                    !innerSelf.isListening) {
                                    return;
                                }
                                [innerSelf startNewRecognitionUtteranceOnMainWithError:nil];
                            }
                        );
                    } else {
                        [strongSelf completeUtteranceOnMainForGen:myUtteranceGen finalText:@""];
                    }
                    return;
                }

                strongSelf.consecutiveFailures += 1;

                // If VoiceProcessingIO caused an incompatible stream on an external audio device,
                // automatically fall back to standard mic capture without dropping the call.
                if (strongSelf.voiceProcessingActive && strongSelf.consecutiveFailures == 1) {
                    [strongSelf rebuildEngineWithoutVoiceProcessingOnMain];
                    return;
                }

                if (strongSelf.consecutiveFailures == 1 &&
                    strongSelf.continuousMode &&
                    strongSelf.audioEngine &&
                    strongSelf.audioEngine.isRunning) {
                    strongSelf.utteranceFinalized = YES;
                    [strongSelf detachCurrentUtteranceOnMain];
                    dispatch_after(
                        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(220 * NSEC_PER_MSEC)),
                        dispatch_get_main_queue(),
                        ^{
                            __strong typeof(weakSelf) innerSelf = weakSelf;
                            if (!innerSelf ||
                                innerSelf.engineGen != myEngineGen ||
                                !innerSelf.continuousMode ||
                                !innerSelf.isListening) {
                                return;
                            }
                            [innerSelf startNewRecognitionUtteranceOnMainWithError:nil];
                        }
                    );
                    return;
                }

                [strongSelf teardownAudioOnMain];
                emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);

                NSString *friendlyMsg = (code == 203 || code == 201)
                    ? [NSString stringWithFormat:
                        @"macOS Speech Recognition could not transcribe audio (error %ld). Make sure Dictation is turned ON in System Settings > Keyboard > Dictation.",
                        (long)code]
                    : [NSString stringWithFormat:
                        @"Speech recognition error (%ld): %@",
                        (long)code,
                        error.localizedDescription ?: @"Interrupted"];
                emit_voice_event(VOICE_EVENT_ERROR, friendlyMsg, 0.0f);
            }
        });
    }];

    dispatch_source_t timer = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_TIMER,
        0,
        0,
        dispatch_get_main_queue()
    );
    dispatch_source_set_timer(
        timer,
        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(160 * NSEC_PER_MSEC)),
        120 * NSEC_PER_MSEC,
        25 * NSEC_PER_MSEC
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
        BOOL gatedByTts =
            (strongSelf.isSynthesizerSpeaking ||
             tNow < strongSelf.ttsTailUntil ||
             strongSelf.utteranceTouchedTts) &&
            !strongSelf.bargeInUnlockedCurrentUtterance;

        if (gatedByTts) {
            return;
        }

        BOOL hasText = strongSelf.latestTranscript.length > 0;
        if (hasText) {
            CFAbsoluteTime sinceWord = tNow - strongSelf.lastSpeechChangeTime;
            CFAbsoluteTime sinceVoice = tNow - strongSelf.lastAudioVoiceTime;
            if ((sinceWord >= 0.92 && sinceVoice >= 0.58) || sinceWord >= 1.65) {
                NSString *finalText = [strongSelf.latestTranscript copy] ?: @"";
                [strongSelf completeUtteranceOnMainForGen:myUtteranceGen finalText:finalText];
            }
        } else if (strongSelf.continuousMode) {
            if ((tNow - strongSelf.utteranceStartTime) >= 45.0) {
                strongSelf.utteranceFinalized = YES;
                [strongSelf detachCurrentUtteranceOnMain];
                dispatch_after(
                    dispatch_time(DISPATCH_TIME_NOW, (int64_t)(80 * NSEC_PER_MSEC)),
                    dispatch_get_main_queue(),
                    ^{
                        __strong typeof(weakSelf) innerSelf = weakSelf;
                        if (innerSelf && innerSelf.engineGen == myEngineGen && innerSelf.isListening) {
                            [innerSelf startNewRecognitionUtteranceOnMainWithError:nil];
                        }
                    }
                );
            }
        } else if ((tNow - strongSelf.utteranceStartTime) >= 12.0) {
            [strongSelf completeUtteranceOnMainForGen:myUtteranceGen finalText:@""];
        }
    });
    self.silenceTimer = timer;
    dispatch_resume(timer);

    return YES;
}

- (void)completeUtteranceOnMainForGen:(uint64_t)uGen finalText:(NSString *)finalText {
    if (self.utteranceGen != uGen || self.utteranceFinalized) {
        return;
    }
    self.utteranceFinalized = YES;

    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    BOOL suppressTtsEcho =
        (self.utteranceTouchedTts ||
         self.isSynthesizerSpeaking ||
         now < self.ttsTailUntil) &&
        !self.bargeInUnlockedCurrentUtterance;

    NSString *cleanText = suppressTtsEcho
        ? @""
        : ([finalText stringByTrimmingCharactersInSet:
              [NSCharacterSet whitespaceAndNewlineCharacterSet]] ?: @"");

    if (self.continuousMode && self.audioEngine && self.audioEngine.isRunning) {
        uint64_t myEngineGen = self.engineGen;
        [self detachCurrentUtteranceOnMain];
        if (cleanText.length > 0) {
            emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, cleanText, 0.0f);
        }
        __weak typeof(self) weakSelf = self;
        dispatch_after(
            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(70 * NSEC_PER_MSEC)),
            dispatch_get_main_queue(),
            ^{
                __strong typeof(weakSelf) strongSelf = weakSelf;
                if (strongSelf &&
                    strongSelf.engineGen == myEngineGen &&
                    strongSelf.continuousMode &&
                    strongSelf.isListening) {
                    [strongSelf startNewRecognitionUtteranceOnMainWithError:nil];
                }
            }
        );
    } else {
        [self teardownAudioOnMain];
        emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);
        if (!suppressTtsEcho) {
            emit_voice_event(VOICE_EVENT_FINAL_TRANSCRIPT, cleanText, 0.0f);
        }
    }
}

- (BOOL)startListeningWithLocale:(NSString *)bcp47
                  continuousMode:(BOOL)continuous
                    interruptTts:(BOOL)interruptTts
                        outError:(NSString **)outError {
    __block BOOL ok = NO;
    __block NSString *errMsg = nil;

    run_on_main_sync(^{
        if (interruptTts) {
            [self stopSpeakingForBargeIn:NO];
        }

        if (self.isListening &&
            self.audioEngine &&
            self.audioEngine.isRunning &&
            [self.currentLocaleId isEqualToString:bcp47]) {
            self.continuousMode = continuous;
            if (!self.recognitionTask || self.utteranceFinalized) {
                ok = [self startNewRecognitionUtteranceOnMainWithError:&errMsg];
            } else {
                ok = YES;
            }
            return;
        }

        [self teardownAudioOnMain];

        SFSpeechRecognizer *recognizer = create_best_recognizer(bcp47);
        if (!recognizer || !recognizer.isAvailable) {
            errMsg = @"Speech recognition is unavailable. Turn ON Dictation in System Settings > Keyboard > Dictation.";
            return;
        }

        self.speechRecognizer = recognizer;
        self.currentLocaleId = bcp47;
        self.continuousMode = continuous;
        self.consecutiveFailures = 0;
        self.engineGen += 1;
        uint64_t myEngineGen = self.engineGen;
        self.lastLevelEmitTime = 0.0;

        // Enable macOS hardware Acoustic Echo Cancellation first; fall back cleanly if unsupported
        NSString *engineErr = nil;
        BOOL started = [self startAudioEngineOnMainForGen:myEngineGen
                                    enableVoiceProcessing:YES
                                                 outError:&engineErr];
        if (!started) {
            engineErr = nil;
            started = [self startAudioEngineOnMainForGen:myEngineGen
                                   enableVoiceProcessing:NO
                                                outError:&engineErr];
        }
        if (!started) {
            errMsg = engineErr ?: @"Could not start microphone audio engine.";
            [self teardownAudioOnMain];
            return;
        }

        fprintf(
            stderr,
            "[macos_voice] Listening active (locale=%s, hardwareAEC=%d)\n",
            [[recognizer.locale localeIdentifier] UTF8String],
            self.voiceProcessingActive ? 1 : 0
        );

        self.isListening = YES;
        if (![self startNewRecognitionUtteranceOnMainWithError:&errMsg]) {
            [self teardownAudioOnMain];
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
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!self.isListening || self.utteranceFinalized) {
            return;
        }
        self.bargeInUnlockedCurrentUtterance = YES;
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
            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(160 * NSEC_PER_MSEC)),
            dispatch_get_main_queue(),
            ^{
                __strong typeof(weakSelf) strongSelf = weakSelf;
                if (!strongSelf || strongSelf.utteranceGen != uGen || strongSelf.utteranceFinalized) {
                    return;
                }
                NSString *finalText = [strongSelf.latestTranscript copy] ?: @"";
                [strongSelf completeUtteranceOnMainForGen:uGen finalText:finalText];
            }
        );
    });
}

- (void)cancelListening {
    dispatch_async(dispatch_get_main_queue(), ^{
        self.latestTranscript = @"";
        [self teardownAudioOnMain];
        emit_voice_event(VOICE_EVENT_AUDIO_LEVEL, nil, 0.0f);
    });
}

- (void)schedulePostTtsEchoFlushOnMain {
    [self cancelPendingPostTtsFlushOnMain];
    self.ttsTailUntil = CFAbsoluteTimeGetCurrent() + 0.08;

    __weak typeof(self) weakSelf = self;
    dispatch_block_t flushBlock = dispatch_block_create(0, ^{
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf) return;
        strongSelf.pendingPostTtsFlushBlock = nil;
        strongSelf.ttsTailUntil = 0.0;

        // Fast 80ms post-TTS reset so any buffered speaker tail is cleared BEFORE the user replies
        if (!strongSelf.isSynthesizerSpeaking &&
            !strongSelf.bargeInUnlockedCurrentUtterance &&
            strongSelf.isListening &&
            strongSelf.continuousMode &&
            strongSelf.audioEngine &&
            strongSelf.audioEngine.isRunning) {
            strongSelf.utteranceFinalized = YES;
            strongSelf.latestTranscript = @"";
            [strongSelf startNewRecognitionUtteranceOnMainWithError:nil];
        }
    });

    self.pendingPostTtsFlushBlock = flushBlock;
    dispatch_after(
        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(80 * NSEC_PER_MSEC)),
        dispatch_get_main_queue(),
        flushBlock
    );
}

- (void)speakText:(NSString *)text
           locale:(NSString *)bcp47
        interrupt:(BOOL)interrupt
   rateMultiplier:(float)rateMultiplier {
    NSString *trimmed = [text stringByTrimmingCharactersInSet:
        [NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (trimmed.length == 0) return;

    dispatch_block_t block = ^{
        [self cancelPendingPostTtsFlushOnMain];
        [self ensureSynthesizerOnMain];

        if (interrupt) {
            [self.activeUtteranceSet removeAllObjects];
            if (self.synthesizer.isSpeaking) {
                [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
            }
        }

        if (!self.isSynthesizerSpeaking) {
            self.latestTranscript = @"";
            self.bargeInUnlockedCurrentUtterance = NO;
            self.voiceOnsetFrames = 0;
        }
        self.utteranceTouchedTts = YES;
        self.isSynthesizerSpeaking = YES;
        self.ttsTailUntil = CFAbsoluteTimeGetCurrent() + 30.0;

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
        [self.synthesizer speakUtterance:utterance];
    };

    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_async(dispatch_get_main_queue(), block);
    }
}

- (void)stopSpeakingForBargeIn:(BOOL)forBargeIn {
    dispatch_block_t block = ^{
        [self cancelPendingPostTtsFlushOnMain];

        BOOL hadActive = (self.activeUtteranceSet.count > 0) ||
                         (self.synthesizer && self.synthesizer.isSpeaking) ||
                         self.isSynthesizerSpeaking;
        [self.activeUtteranceSet removeAllObjects];
        self.isSynthesizerSpeaking = NO;
        self.voiceOnsetFrames = 0;

        if (self.synthesizer && self.synthesizer.isSpeaking) {
            [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
        }

        if (forBargeIn) {
            self.bargeInUnlockedCurrentUtterance = YES;
            self.ttsTailUntil = 0.0;
        } else if (hadActive && self.isListening && self.continuousMode) {
            self.bargeInUnlockedCurrentUtterance = NO;
            [self schedulePostTtsEchoFlushOnMain];
        } else {
            self.ttsTailUntil = 0.0;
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
    [self cancelPendingPostTtsFlushOnMain];
    self.isSynthesizerSpeaking = YES;
    self.utteranceTouchedTts = YES;
    self.ttsTailUntil = CFAbsoluteTimeGetCurrent() + 30.0;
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
        [self schedulePostTtsEchoFlushOnMain];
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
        if (!self.bargeInUnlockedCurrentUtterance) {
            [self schedulePostTtsEchoFlushOnMain];
        }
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

        SFSpeechRecognizer *probe = create_best_recognizer(@"en-US");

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
        run_on_main_sync(^{
            opened = [[NSWorkspace sharedWorkspace] openURL:url];
        });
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

void macos_voice_stop_speaking(bool for_barge_in) {
    @autoreleasepool {
        [[LocalDeskVoiceController shared] stopSpeakingForBargeIn:for_barge_in ? YES : NO];
    }
}

void macos_voice_free_string(char *ptr) {
    if (ptr) free(ptr);
}
