import whisper
class Whisper:
    def __init__(self):
        self.model = whisper.load_model("turbo")
    def transcribe_audio(self, audio_path):
        result = self.model.transcribe(audio_path)
        return result["text"]