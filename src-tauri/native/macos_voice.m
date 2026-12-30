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

typedef void (*macos_voice_event_cb)(int event_type, const char *text_utf8, float level);

static macos_voice_event_cb g_voice_cb = NULL;

// ---- Speech-to-text engine ----
// SYSTEM:  Apple's SFSpeechRecognizer transcribes inside this file (the original behaviour).
// WHISPER: this file only records. It cuts the microphone signal into utterances and hands the
//          raw audio to the host, which transcribes it with a local Whisper model.
#define VOICE_ENGINE_SYSTEM  0
#define VOICE_ENGINE_WHISPER 1

#define VOICE_AUDIO_PARTIAL 1 // the utterance so far, while the user is still talking
#define VOICE_AUDIO_FINAL   2 // a finished utterance (sample_count 0 = it was only noise)

#define VOICE_AUDIO_FLAG_TOUCHED_TTS    1 // the assistant was speaking while this was recorded
#define VOICE_AUDIO_FLAG_UNLOCKED       2 // the user was already known to be interrupting
#define VOICE_AUDIO_FLAG_ECHO_CANCELLED 4 // recorded through the echo-cancelling microphone path

// `samples` is 16 kHz mono float PCM and is only valid for the duration of the call.
typedef void (*macos_voice_audio_cb)(
    int kind,
    const float *samples,
    uint32_t sample_count,
    uint64_t utterance_id,
    int flags,
    uint32_t voiced_ms
);

static macos_voice_audio_cb g_voice_audio_cb = NULL;
static int g_voice_engine = VOICE_ENGINE_SYSTEM;

static const double kWhisperSampleRate = 16000.0;
static const double kSegPreRollSec = 0.45;       // audio kept from just before speech starts
static const double kSegOnsetVoicedSec = 0.08;   // this much continuous sound starts an utterance
static const double kSegEndSilenceSec = 0.75;    // this much quiet ends it
static const double kSegMaxUtteranceSec = 28.0;  // Whisper works on 30 s windows
static const double kSegMinVoicedSec = 0.20;     // less than this is a click or a cough
static const double kSegFirstSnapshotSec = 0.7;
static const double kSegSnapshotEverySec = 1.0;
static const float kSegFloorQuiet = 0.011f;
static const float kSegFloorDuringTts = 0.028f;
static const float kSegFloorMax = 0.05f;
// Audio that starts this soon after the assistant stops speaking is still flagged as recorded
// during its speech (room echo, the end of the speaker output). Matches ECHO_TAIL_MS in the app.
static const double kPostTtsEchoFlagSec = 1.5;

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
@property (nonatomic, assign) BOOL isListening;
@property (nonatomic, assign) BOOL continuousMode;
@property (nonatomic, assign) BOOL utteranceFinalized;
@property (nonatomic, assign) BOOL utteranceTouchedTts;
@property (nonatomic, assign) BOOL bargeInUnlockedCurrentUtterance;
@property (nonatomic, assign) CFAbsoluteTime ttsTailUntil;
// Whisper: audio that starts before this time is flagged as recorded during speech (see
// kPostTtsEchoFlagSec). Longer than ttsTailUntil, which also raises the mic's speech threshold.
@property (nonatomic, assign) CFAbsoluteTime ttsEchoFlagUntil;
@property (nonatomic, assign) CFAbsoluteTime utteranceStartTime;
@property (nonatomic, assign) CFAbsoluteTime lastSpeechChangeTime;
@property (nonatomic, assign) CFAbsoluteTime lastAudioVoiceTime;
@property (nonatomic, assign) CFAbsoluteTime lastLevelEmitTime;

@property (nonatomic, strong) AVSpeechSynthesizer *synthesizer;
@property (nonatomic, strong) NSMutableSet<AVSpeechUtterance *> *activeUtteranceSet;
@property (nonatomic, assign) BOOL isSynthesizerSpeaking;
// Monotonic TTS turn counter. A stop raises it; any speak request carrying an older epoch
// (e.g. a chunk that was already in flight when the user barged in) is dropped.
@property (nonatomic, assign) uint64_t ttsEpoch;
// YES while the microphone runs through Apple's voice-processing unit (acoustic echo cancellation),
// which removes the assistant's own speaker output from the mic signal before recognition.
@property (nonatomic, assign) BOOL echoCancellationActive;

// ---- Whisper capture (see VOICE_ENGINE_WHISPER). Everything below is guarded by segLock. ----
@property (nonatomic, assign) BOOL whisperMode;
@property (nonatomic, strong) NSObject *segLock;
@property (nonatomic, strong) NSMutableData *segPreRoll;
@property (nonatomic, strong) NSMutableData *segSpeech;
@property (nonatomic, assign) uint64_t segEngineGen;
@property (nonatomic, assign) uint64_t segUtteranceId;
@property (nonatomic, assign) BOOL segInSpeech;
@property (nonatomic, assign) BOOL segTouchedTts;
@property (nonatomic, assign) BOOL segCommitRequested;
@property (nonatomic, assign) NSInteger segSnapshotCount;
@property (nonatomic, assign) double segNoiseFloor;
@property (nonatomic, assign) double segOnsetSec;
@property (nonatomic, assign) double segVoicedSec;
@property (nonatomic, assign) double segTrailingSilenceSec;
@property (nonatomic, assign) double segSinceSnapshotSec;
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
        _isListening = NO;
        _continuousMode = NO;
        _utteranceFinalized = NO;
        _utteranceTouchedTts = NO;
        _bargeInUnlockedCurrentUtterance = NO;
        _ttsTailUntil = 0.0;
        _ttsEchoFlagUntil = 0.0;
        _isSynthesizerSpeaking = NO;
        _whisperMode = NO;
        _segLock = [[NSObject alloc] init];
        _segPreRoll = [NSMutableData data];
        _segSpeech = [NSMutableData data];
        _segNoiseFloor = 0.004;
    }
    return self;
}

// ---------------- Whisper capture: cutting the microphone signal into utterances ----------------

// Forgets any half-recorded utterance. Audio from an engine other than `gen` is ignored from
// here on, so a tap callback that was already running when the microphone stopped cannot leak in.
- (void)resetWhisperSegmentForEngineGen:(uint64_t)gen {
    @synchronized(self.segLock) {
        self.segEngineGen = gen;
        self.segInSpeech = NO;
        self.segTouchedTts = NO;
        self.segCommitRequested = NO;
        self.segSnapshotCount = 0;
        self.segOnsetSec = 0.0;
        self.segVoicedSec = 0.0;
        self.segTrailingSilenceSec = 0.0;
        self.segSinceSnapshotSec = 0.0;
        [self.segSpeech setLength:0];
        [self.segPreRoll setLength:0];
    }
}

// Called for every microphone buffer (already 16 kHz mono) while Whisper capture is on.
// An utterance starts when sound rises above the background, and ends after a short silence.
// The finished audio goes to the host for transcription; while the user is still talking,
// snapshots of the utterance so far go out about once a second for the live transcript.
//
// Nothing is thrown away here because the assistant happened to be speaking: such audio is
// flagged instead, and the app decides from the transcript whether it was the user or an echo.
- (void)whisperConsumeSamples:(const float *)samples
                        count:(NSUInteger)count
                          rms:(float)rms
                  inTtsOutput:(BOOL)inTtsOutput
                     unlocked:(BOOL)unlocked
                    engineGen:(uint64_t)gen {
    macos_voice_audio_cb cb = g_voice_audio_cb;
    if (!cb || !samples || count == 0) return;

    NSData *outData = nil;
    int outKind = 0;
    int outFlags = 0;
    uint64_t outUtteranceId = 0;
    uint32_t outVoicedMs = 0;
    // Flagged for a while after the speech itself ended (kPostTtsEchoFlagSec); the speech
    // threshold and the background level use only inTtsOutput.
    const BOOL echoFlagged =
        inTtsOutput || (CFAbsoluteTimeGetCurrent() < self.ttsEchoFlagUntil);

    @synchronized(self.segLock) {
        if (self.segEngineGen != gen) return;

        const double dur = (double)count / kWhisperSampleRate;
        const NSUInteger byteCount = count * sizeof(float);

        // Background level: follows quiet moments quickly and creeps up slowly, so a fan that
        // switches on stops counting as speech after a few seconds. Not updated while the
        // assistant talks, or its own voice would be learned as background.
        if (!inTtsOutput) {
            double noise = self.segNoiseFloor;
            if ((double)rms < noise) {
                noise = noise * 0.7 + (double)rms * 0.3;
            } else {
                noise += ((double)rms - noise) * fmin(1.0, 0.15 * dur);
            }
            self.segNoiseFloor = fmax(0.0005, noise);
        }

        float quietFloor = (float)(self.segNoiseFloor * 3.0);
        if (quietFloor < kSegFloorQuiet) quietFloor = kSegFloorQuiet;
        if (quietFloor > kSegFloorMax) quietFloor = kSegFloorMax;
        float floorNow = quietFloor;
        if (inTtsOutput && !unlocked && floorNow < kSegFloorDuringTts) {
            floorNow = kSegFloorDuringTts;
        }
        BOOL voiced = rms > floorNow;

        if (!self.segInSpeech) {
            self.segCommitRequested = NO;

            [self.segPreRoll appendBytes:samples length:byteCount];
            const NSUInteger maxPreRollBytes =
                (NSUInteger)(kSegPreRollSec * kWhisperSampleRate) * sizeof(float);
            if (self.segPreRoll.length > maxPreRollBytes) {
                NSUInteger drop = self.segPreRoll.length - maxPreRollBytes;
                drop -= drop % sizeof(float);
                [self.segPreRoll replaceBytesInRange:NSMakeRange(0, drop) withBytes:NULL length:0];
            }

            self.segOnsetSec = voiced ? (self.segOnsetSec + dur) : 0.0;
            if (self.segOnsetSec >= kSegOnsetVoicedSec) {
                self.segInSpeech = YES;
                self.segUtteranceId += 1;
                [self.segSpeech setLength:0];
                [self.segSpeech appendData:self.segPreRoll];
                [self.segPreRoll setLength:0];
                self.segVoicedSec = self.segOnsetSec;
                self.segOnsetSec = 0.0;
                self.segTrailingSilenceSec = 0.0;
                self.segSinceSnapshotSec = 0.0;
                self.segSnapshotCount = 0;
                self.segTouchedTts = echoFlagged;
            }
            return;
        }

        [self.segSpeech appendBytes:samples length:byteCount];
        if (echoFlagged) self.segTouchedTts = YES;
        if (voiced) {
            self.segVoicedSec += dur;
            self.segTrailingSilenceSec = 0.0;
        } else {
            self.segTrailingSilenceSec += dur;
        }
        self.segSinceSnapshotSec += dur;

        const double totalSec =
            (double)(self.segSpeech.length / sizeof(float)) / kWhisperSampleRate;
        BOOL finished = self.segTrailingSilenceSec >= kSegEndSilenceSec ||
                        totalSec >= kSegMaxUtteranceSec ||
                        self.segCommitRequested;

        if (finished) {
            BOOL keep = self.segVoicedSec >= kSegMinVoicedSec;
            outKind = VOICE_AUDIO_FINAL;
            outData = keep ? [self.segSpeech copy] : [NSData data];
        } else {
            double due = (self.segSnapshotCount == 0) ? kSegFirstSnapshotSec : kSegSnapshotEverySec;
            if (self.segSinceSnapshotSec >= due &&
                self.segTrailingSilenceSec < 0.3 &&
                self.segVoicedSec >= 0.3) {
                outKind = VOICE_AUDIO_PARTIAL;
                outData = [self.segSpeech copy];
                self.segSinceSnapshotSec = 0.0;
                self.segSnapshotCount += 1;
            }
        }

        if (outKind != 0) {
            outUtteranceId = self.segUtteranceId;
            outVoicedMs = (uint32_t)llround(fmin(self.segVoicedSec, 600.0) * 1000.0);
            if (self.segTouchedTts) outFlags |= VOICE_AUDIO_FLAG_TOUCHED_TTS;
            if (unlocked) outFlags |= VOICE_AUDIO_FLAG_UNLOCKED;
            if (self.echoCancellationActive) outFlags |= VOICE_AUDIO_FLAG_ECHO_CANCELLED;
        }

        if (outKind == VOICE_AUDIO_FINAL) {
            self.segInSpeech = NO;
            self.segTouchedTts = NO;
            self.segCommitRequested = NO;
            self.segSnapshotCount = 0;
            self.segOnsetSec = 0.0;
            self.segVoicedSec = 0.0;
            self.segTrailingSilenceSec = 0.0;
            self.segSinceSnapshotSec = 0.0;
            [self.segSpeech setLength:0];
        }
    }

    if (outKind != 0 && outData) {
        cb(
            outKind,
            (const float *)outData.bytes,
            (uint32_t)(outData.length / sizeof(float)),
            outUtteranceId,
            outFlags,
            outVoicedMs
        );
    }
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
    [self resetWhisperSegmentForEngineGen:self.engineGen];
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
    self.isListening = NO;
    self.continuousMode = NO;
    self.echoCancellationActive = NO;
}

// Starts the microphone engine. First tries Apple's voice-processing I/O (echo cancellation +
// noise suppression) so the recognizer never hears the assistant's own TTS coming out of the
// speakers; if the current audio devices refuse it, falls back to the raw microphone and the
// text-level echo filter in the frontend remains the only defence.
- (BOOL)startAudioEngineOnMainForGen:(uint64_t)myEngineGen outError:(NSString **)outError {
    NSString *vpErr = nil;
    if ([self startAudioEngineOnMainForGen:myEngineGen voiceProcessing:YES outError:&vpErr]) {
        self.echoCancellationActive = YES;
        return YES;
    }
    fprintf(
        stderr,
        "[macos_voice] echo cancellation unavailable (%s); using raw microphone\n",
        vpErr ? [vpErr UTF8String] : "unknown reason"
    );
    self.echoCancellationActive = NO;
    return [self startAudioEngineOnMainForGen:myEngineGen voiceProcessing:NO outError:outError];
}

- (BOOL)startAudioEngineOnMainForGen:(uint64_t)myEngineGen
                     voiceProcessing:(BOOL)useVoiceProcessing
                            outError:(NSString **)outError {
    AVAudioEngine *engine = [[AVAudioEngine alloc] init];
    AVAudioInputNode *inputNode = engine.inputNode;
    if (!inputNode) {
        if (outError) *outError = @"No microphone input device was found.";
        return NO;
    }

    if (useVoiceProcessing) {
        BOOL vpEnabled = NO;
        NSError *vpError = nil;
        if (@available(macOS 10.15, *)) {
            @try {
                // Must be switched on while the engine is stopped and before reading formats:
                // the voice-processing unit changes the input node's stream format.
                vpEnabled = [inputNode setVoiceProcessingEnabled:YES error:&vpError];
            } @catch (NSException *exception) {
                (void)exception;
                vpEnabled = NO;
            }
        }
        if (!vpEnabled || vpError) {
            if (outError) {
                *outError = vpError.localizedDescription ?: @"Voice processing could not be enabled.";
            }
            return NO;
        }
#if defined(__MAC_14_0)
        if (@available(macOS 14.0, *)) {
            // Voice processing lowers ("ducks") every other sound on the output device, which
            // includes our own TTS voice. Keep that ducking at the minimum the system allows.
            AVAudioVoiceProcessingOtherAudioDuckingConfiguration ducking;
            ducking.enableAdvancedDucking = NO;
            ducking.duckingLevel = AVAudioVoiceProcessingOtherAudioDuckingLevelMin;
            inputNode.voiceProcessingOtherAudioDuckingConfiguration = ducking;
        }
#endif
    }

    AVAudioFormat *recordingFormat = [inputNode outputFormatForBus:0];
    if (!recordingFormat || recordingFormat.channelCount == 0 || recordingFormat.sampleRate <= 0.0) {
        if (outError) *outError = @"Microphone audio format is invalid or disconnected.";
        return NO;
    }

    AVAudioFormat *monoFormat = [[AVAudioFormat alloc]
        initStandardFormatWithSampleRate:recordingFormat.sampleRate
                                channels:1];
    if (!monoFormat) {
        if (outError) *outError = @"Could not create mono PCM tap format.";
        return NO;
    }

    // Whisper wants 16 kHz mono. The microphone usually runs at 44.1 or 48 kHz, so resample
    // with the system converter (it low-pass filters; plain decimation would alias).
    BOOL whisperCapture = self.whisperMode;
    BOOL needsResample = fabs(recordingFormat.sampleRate - kWhisperSampleRate) > 0.5;
    AVAudioFormat *whisperFormat = nil;
    AVAudioConverter *whisperConverter = nil;
    if (whisperCapture && needsResample) {
        whisperFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                         sampleRate:kWhisperSampleRate
                                                           channels:1
                                                        interleaved:NO];
        if (whisperFormat) {
            whisperConverter = [[AVAudioConverter alloc] initFromFormat:monoFormat
                                                               toFormat:whisperFormat];
        }
        if (!whisperFormat || !whisperConverter) {
            if (outError) *outError = @"Could not prepare microphone audio for speech recognition.";
            return NO;
        }
    }
    const double inputSampleRate = recordingFormat.sampleRate;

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

            AVAudioFrameCount frames = buffer.frameLength;
            if (frames == 0) return;

            AVAudioPCMBuffer *monoBuf = [[AVAudioPCMBuffer alloc]
                initWithPCMFormat:monoFormat
                    frameCapacity:frames];
            if (!monoBuf) return;
            monoBuf.frameLength = frames;

            float *dst = monoBuf.floatChannelData[0];
            double sumSq = 0.0;

            if (buffer.floatChannelData != NULL) {
                const float *src = buffer.floatChannelData[0];
                memcpy(dst, src, (size_t)frames * sizeof(float));
                for (AVAudioFrameCount i = 0; i < frames; i++) {
                    double s = (double)src[i];
                    sumSq += s * s;
                }
            } else if (buffer.int16ChannelData != NULL) {
                const int16_t *src = buffer.int16ChannelData[0];
                for (AVAudioFrameCount i = 0; i < frames; i++) {
                    float f = (float)src[i] / 32768.0f;
                    dst[i] = f;
                    sumSq += (double)f * (double)f;
                }
            } else {
                return;
            }

            float rms = (float)sqrt(sumSq / (double)frames);
            CFAbsoluteTime tapNow = CFAbsoluteTimeGetCurrent();
            BOOL inTtsOutput =
                strongSelf.isSynthesizerSpeaking || (tapNow < strongSelf.ttsTailUntil);
            BOOL unlockedNow = strongSelf.bargeInUnlockedCurrentUtterance;

            if (whisperCapture) {
                if (!whisperConverter) {
                    // The microphone already delivers 16 kHz.
                    [strongSelf whisperConsumeSamples:dst
                                                count:(NSUInteger)frames
                                                  rms:rms
                                          inTtsOutput:inTtsOutput
                                             unlocked:unlockedNow
                                            engineGen:myEngineGen];
                } else {
                    AVAudioFrameCount outCapacity = (AVAudioFrameCount)ceil(
                        (double)frames * kWhisperSampleRate / inputSampleRate) + 64;
                    AVAudioPCMBuffer *outBuf = [[AVAudioPCMBuffer alloc]
                        initWithPCMFormat:whisperFormat
                            frameCapacity:outCapacity];
                    if (outBuf) {
                        __block BOOL supplied = NO;
                        NSError *convErr = nil;
                        AVAudioConverterOutputStatus convStatus = [whisperConverter
                            convertToBuffer:outBuf
                                      error:&convErr
                         withInputFromBlock:^AVAudioBuffer * _Nullable(
                             AVAudioPacketCount inNumberOfPackets,
                             AVAudioConverterInputStatus * _Nonnull outStatus
                         ) {
                            (void)inNumberOfPackets;
                            if (supplied) {
                                // Nothing more right now; the converter keeps its filter state
                                // for the next microphone buffer.
                                *outStatus = AVAudioConverterInputStatus_NoDataNow;
                                return nil;
                            }
                            supplied = YES;
                            *outStatus = AVAudioConverterInputStatus_HaveData;
                            return monoBuf;
                        }];
                        if (convStatus != AVAudioConverterOutputStatus_Error &&
                            outBuf.frameLength > 0 &&
                            outBuf.floatChannelData != NULL) {
                            [strongSelf whisperConsumeSamples:outBuf.floatChannelData[0]
                                                        count:(NSUInteger)outBuf.frameLength
                                                          rms:rms
                                                  inTtsOutput:inTtsOutput
                                                     unlocked:unlockedNow
                                                    engineGen:myEngineGen];
                        }
                    }
                }
            } else {
                SFSpeechAudioBufferRecognitionRequest *activeReq = nil;
                @synchronized(strongSelf.tapLock) {
                    activeReq = strongSelf.recognitionRequest;
                }
                if (activeReq) {
                    [activeReq appendAudioPCMBuffer:monoBuf];
                }
            }

            float speechFloor = (inTtsOutput && !unlockedNow) ? 0.028f : 0.011f;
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
                    (inTtsOutput && !unlockedNow) ? 0.0f : fminf(1.0f, rms * 10.0f);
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
    return YES;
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
    if (@available(macOS 10.15, *)) {
        request.taskHint = SFSpeechRecognitionTaskHintDictation;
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
                            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(100 * NSEC_PER_MSEC)),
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
                fprintf(
                    stderr,
                    "[macos_voice] SFSpeechRecognizer error (domain=%s, code=%ld): %s\n",
                    [[error domain] UTF8String],
                    (long)code,
                    [[error localizedDescription] UTF8String]
                );

                if (strongSelf.consecutiveFailures == 1 &&
                    strongSelf.continuousMode &&
                    strongSelf.audioEngine &&
                    strongSelf.audioEngine.isRunning) {
                    strongSelf.utteranceFinalized = YES;
                    [strongSelf detachCurrentUtteranceOnMain];
                    dispatch_after(
                        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(250 * NSEC_PER_MSEC)),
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

                NSString *friendlyMsg = nil;
                if (code == 203 || code == 201) {
                    friendlyMsg = [NSString stringWithFormat:
                        @"macOS Speech Recognition could not transcribe audio (error %ld). Make sure Dictation is turned ON in System Settings > Keyboard > Dictation.",
                        (long)code];
                } else {
                    friendlyMsg = [NSString stringWithFormat:
                        @"Speech recognition error (%ld): %@",
                        (long)code,
                        error.localizedDescription ?: @"Interrupted"];
                }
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
        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(180 * NSEC_PER_MSEC)),
        140 * NSEC_PER_MSEC,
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
            if ((sinceWord >= 1.02 && sinceVoice >= 0.65) || sinceWord >= 1.80) {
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
            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(80 * NSEC_PER_MSEC)),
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
              outEchoCancelling:(BOOL *)outEchoCancelling
                        outError:(NSString **)outError {
    __block BOOL ok = NO;
    __block BOOL aecActive = NO;
    __block NSString *errMsg = nil;

    run_on_main_sync(^{
        if (interruptTts) {
            [self stopSpeakingForBargeIn:NO epoch:0];
        }

        BOOL wantWhisper = (g_voice_engine == VOICE_ENGINE_WHISPER);

        if (self.isListening &&
            self.audioEngine &&
            self.audioEngine.isRunning &&
            self.whisperMode == wantWhisper &&
            [self.currentLocaleId isEqualToString:bcp47]) {
            self.continuousMode = continuous;
            if (wantWhisper) {
                ok = YES;
            } else if (!self.recognitionTask || self.utteranceFinalized) {
                ok = [self startNewRecognitionUtteranceOnMainWithError:&errMsg];
            } else {
                ok = YES;
            }
            aecActive = self.echoCancellationActive;
            return;
        }

        [self teardownAudioOnMain];

        if (wantWhisper) {
            // Record only: the host transcribes with Whisper, so Apple's recognizer (and its
            // Speech Recognition permission) is not involved at all.
            self.whisperMode = YES;
            self.speechRecognizer = nil;
            self.currentLocaleId = bcp47;
            self.continuousMode = continuous;
            self.consecutiveFailures = 0;
            self.engineGen += 1;
            uint64_t whisperEngineGen = self.engineGen;
            self.lastLevelEmitTime = 0.0;
            [self resetWhisperSegmentForEngineGen:whisperEngineGen];

            NSString *whisperEngineErr = nil;
            if (![self startAudioEngineOnMainForGen:whisperEngineGen outError:&whisperEngineErr]) {
                errMsg = whisperEngineErr ?: @"Could not start microphone audio engine.";
                [self teardownAudioOnMain];
                return;
            }

            self.isListening = YES;
            aecActive = self.echoCancellationActive;
            ok = YES;
            return;
        }

        self.whisperMode = NO;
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

        NSString *engineErr = nil;
        if (![self startAudioEngineOnMainForGen:myEngineGen outError:&engineErr]) {
            errMsg = engineErr ?: @"Could not start microphone audio engine.";
            [self teardownAudioOnMain];
            return;
        }

        self.isListening = YES;
        if (![self startNewRecognitionUtteranceOnMainWithError:&errMsg]) {
            [self teardownAudioOnMain];
            return;
        }

        aecActive = self.echoCancellationActive;
        ok = YES;
    });

    if (outEchoCancelling) {
        *outEchoCancelling = ok ? aecActive : NO;
    }
    if (!ok && outError) {
        *outError = errMsg ?: @"Could not start voice capture.";
    }
    return ok;
}

- (void)commitCurrentUtteranceNow {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (self.isListening && self.whisperMode) {
            // "Send now": close the utterance at the next microphone buffer.
            self.bargeInUnlockedCurrentUtterance = YES;
            @synchronized(self.segLock) {
                if (self.segInSpeech) {
                    self.segCommitRequested = YES;
                }
            }
            return;
        }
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
            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(180 * NSEC_PER_MSEC)),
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
    CFAbsoluteTime endedAt = CFAbsoluteTimeGetCurrent();
    self.ttsTailUntil = endedAt + 0.45;
    // Whisper audio is flagged for longer than the tail above: a transcript of speaker echo
    // that began just after the speech ended must still be judged as possible echo.
    self.ttsEchoFlagUntil = endedAt + kPostTtsEchoFlagSec;

    __weak typeof(self) weakSelf = self;
    dispatch_block_t flushBlock = dispatch_block_create(0, ^{
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf) return;
        strongSelf.pendingPostTtsFlushBlock = nil;
        strongSelf.ttsTailUntil = 0.0;

        // Whisper capture has no recognizer to restart: audio recorded while the assistant
        // spoke is flagged, and the app judges it from the transcript.
        if (strongSelf.whisperMode) return;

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
        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(450 * NSEC_PER_MSEC)),
        dispatch_get_main_queue(),
        flushBlock
    );
}

- (void)speakText:(NSString *)text
           locale:(NSString *)bcp47
        interrupt:(BOOL)interrupt
   rateMultiplier:(float)rateMultiplier
            epoch:(uint64_t)epoch {
    NSString *trimmed = [text stringByTrimmingCharactersInSet:
        [NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (trimmed.length == 0) return;

    dispatch_block_t block = ^{
        if (epoch != 0) {
            if (epoch < self.ttsEpoch) {
                // Stale chunk from an interrupted/stopped turn: never resume speaking it.
                return;
            }
            self.ttsEpoch = epoch;
        }
        [self cancelPendingPostTtsFlushOnMain];
        [self ensureSynthesizerOnMain];

        if (interrupt) {
            [self.activeUtteranceSet removeAllObjects];
            if (self.synthesizer.isSpeaking) {
                [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
            }
        }

        // New reply starting: re-lock echo gating so the assistant's own voice is never accepted
        // as user speech. (Stale chunks from an interrupted turn are already dropped by epoch.)
        if (!self.isSynthesizerSpeaking) {
            self.latestTranscript = @"";
            self.bargeInUnlockedCurrentUtterance = NO;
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
        // Without echo cancellation, stay slightly below peak so speaker bleed does not saturate the
        // mic. With it, the system ducks our output a little, so play at full level instead.
        BOOL aecLive = self.echoCancellationActive && self.isListening;
        utterance.volume = aecLive ? 1.0f : 0.82f;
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

- (void)stopSpeakingForBargeIn:(BOOL)forBargeIn epoch:(uint64_t)epoch {
    dispatch_block_t block = ^{
        if (epoch > self.ttsEpoch) {
            self.ttsEpoch = epoch;
        }
        [self cancelPendingPostTtsFlushOnMain];

        BOOL hadActive = (self.activeUtteranceSet.count > 0) ||
                         (self.synthesizer && self.synthesizer.isSpeaking) ||
                         self.isSynthesizerSpeaking;
        [self.activeUtteranceSet removeAllObjects];
        self.isSynthesizerSpeaking = NO;

        if (self.synthesizer && self.synthesizer.isSpeaking) {
            [self.synthesizer stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
        }

        if (forBargeIn) {
            // Human interrupted mid-reply: keep the current recognition request alive and unlocked
            self.bargeInUnlockedCurrentUtterance = YES;
            self.ttsTailUntil = 0.0;
            self.ttsEchoFlagUntil = 0.0;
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
    } else if (!self.whisperMode &&
               !self.bargeInUnlockedCurrentUtterance &&
               self.isListening &&
               self.continuousMode &&
               self.audioEngine &&
               self.audioEngine.isRunning &&
               (CFAbsoluteTimeGetCurrent() - self.utteranceStartTime) >= 10.0) {
        // Rotate long TTS-polluted recognition windows between sentences so SFSpeechRecognizer
        // stays fast and sensitive to normal-volume human barge-in during multi-sentence replies.
        self.utteranceFinalized = YES;
        self.latestTranscript = @"";
        [self startNewRecognitionUtteranceOnMainWithError:nil];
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

void macos_voice_set_audio_callback(macos_voice_audio_cb cb) {
    g_voice_audio_cb = cb;
}

// Chooses who transcribes: VOICE_ENGINE_SYSTEM (0) or VOICE_ENGINE_WHISPER (1).
// Takes effect the next time listening starts.
void macos_voice_set_engine(int engine) {
    g_voice_engine = (engine == VOICE_ENGINE_WHISPER) ? VOICE_ENGINE_WHISPER : VOICE_ENGINE_SYSTEM;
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

        // With Whisper nothing is sent to Apple's recognizer, so its permission is neither
        // requested nor required. Only the microphone is.
        BOOL needsSystemSpeech = (g_voice_engine != VOICE_ENGINE_WHISPER);

        SFSpeechRecognizerAuthorizationStatus speechStatus =
            [SFSpeechRecognizer authorizationStatus];
        if (needsSystemSpeech &&
            speechStatus == SFSpeechRecognizerAuthorizationStatusNotDetermined &&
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

        if (out_mic_ok) *out_mic_ok = (micStatus == AVAuthorizationStatusAuthorized);
        if (out_mic_auth_code) *out_mic_auth_code = normalize_mic_status(micStatus);

        if (!needsSystemSpeech) {
            if (out_speech_ok) *out_speech_ok = true;
            if (out_on_device_available) *out_on_device_available = true;
            if (out_speech_auth_code) *out_speech_auth_code = 3;
        } else {
            SFSpeechRecognizer *probe = create_best_recognizer(@"en-US");
            if (out_speech_ok) {
                *out_speech_ok = (speechStatus == SFSpeechRecognizerAuthorizationStatusAuthorized);
            }
            if (out_on_device_available) {
                *out_on_device_available = (probe != nil && probe.supportsOnDeviceRecognition);
            }
            if (out_speech_auth_code) *out_speech_auth_code = normalize_speech_status(speechStatus);
        }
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
    bool *out_echo_cancelling,
    char **out_error
) {
    if (out_error) *out_error = NULL;
    if (out_echo_cancelling) *out_echo_cancelling = false;
    @autoreleasepool {
        NSString *bcp47 = map_language_to_bcp47(lang_utf8);
        NSString *errStr = nil;
        BOOL aecActive = NO;
        BOOL ok = [[LocalDeskVoiceController shared] startListeningWithLocale:bcp47
                                                               continuousMode:continuous_mode ? YES : NO
                                                                 interruptTts:interrupt_tts ? YES : NO
                                                            outEchoCancelling:&aecActive
                                                                     outError:&errStr];
        if (out_echo_cancelling) *out_echo_cancelling = (ok && aecActive) ? true : false;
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
    float rate_multiplier,
    uint64_t epoch
) {
    if (!text_utf8) return;
    @autoreleasepool {
        NSString *text = [NSString stringWithUTF8String:text_utf8];
        if (!text || text.length == 0) return;
        NSString *bcp47 = map_language_to_bcp47(lang_utf8);
        [[LocalDeskVoiceController shared] speakText:text
                                              locale:bcp47
                                           interrupt:interrupt ? YES : NO
                                      rateMultiplier:rate_multiplier
                                               epoch:epoch];
    }
}

void macos_voice_stop_speaking(bool for_barge_in, uint64_t epoch) {
    @autoreleasepool {
        [[LocalDeskVoiceController shared] stopSpeakingForBargeIn:for_barge_in ? YES : NO
                                                            epoch:epoch];
    }
}

void macos_voice_free_string(char *ptr) {
    if (ptr) free(ptr);
}
