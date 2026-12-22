#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <atomic>
#include <vector>

enum Fx { Throw, Reverse, Stutter, Tape, Demon, Doubler, Phone, NumFx };
static const char* fxNames[] = { "THROW", "REVERSE", "STUTTER", "TAPE STOP", "DEMON", "DOUBLER", "PHONE" };
constexpr int numCells = 1024, pageCells = 64;   // 1 cell = 1/8 note, page = 8 bars of 4/4

static float readAt(const std::vector<float>& b, double pos)
{
    const int n = (int) b.size();
    while (pos < 0) pos += n;
    const int i = (int) pos;
    const float f = (float) (pos - i);
    return b[(size_t) (i % n)] * (1 - f) + b[(size_t) ((i + 1) % n)] * f;
}

struct Processor : juce::AudioProcessor
{
    std::array<std::atomic<uint8_t>, numCells> cells {};
    std::array<std::atomic<float>, numCells> peaks {};
    std::atomic<double> playPpq { 0.0 };
    std::atomic<float> mixAmt { 1.0f };

    std::vector<float> dry[2], wet[2], echo[2];
    juce::IIRFilter hp[2], lp[2];
    double sr = 44100, demonPhase = 0, lfo = 0;
    int w = 0, lastCell = -1;
    float gain[NumFx] {};
    int age[NumFx] {}, onset[NumFx] {};

    Processor() : AudioProcessor(BusesProperties()
        .withInput("In", juce::AudioChannelSet::stereo()).withOutput("Out", juce::AudioChannelSet::stereo())) {}

    void prepareToPlay(double rate, int) override
    {
        sr = rate; w = 0;
        for (int c = 0; c < 2; ++c)
        {
            dry[c].assign((size_t) (sr * 12), 0.f); wet[c] = dry[c]; echo[c] = dry[c];
            hp[c].setCoefficients(juce::IIRCoefficients::makeHighPass(sr, 450.0)); hp[c].reset();
            lp[c].setCoefficients(juce::IIRCoefficients::makeLowPass(sr, 3000.0)); lp[c].reset();
        }
    }
    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        double ppq = 0, bpm = 120; bool playing = false;
        if (auto* head = getPlayHead())
            if (auto pos = head->getPosition())
            {
                ppq = pos->getPpqPosition().orFallback(0.0);
                bpm = pos->getBpm().orFallback(120.0);
                playing = pos->getIsPlaying();
            }
        playPpq = ppq;
        const int size = (int) dry[0].size(), chans = juce::jmin(2, buf.getNumChannels());
        const double beat = sr * 60.0 / juce::jmax(40.0, bpm);
        const int slice = (int) (beat / 4), revLen = (int) (beat / 2), delay = (int) (beat * 0.75);
        const double grain = sr * 0.05;
        const float ramp = (float) (1.0 / (sr * 0.004));

        for (int i = 0; i < buf.getNumSamples(); ++i)
        {
            const int cell = (int) std::floor((ppq + i / beat) * 2.0);
            const bool valid = playing && cell >= 0 && cell < numCells;
            const int mask = valid ? cells[(size_t) cell].load() : 0;

            for (int k = 0; k < NumFx; ++k)
            {
                const bool on = (mask >> k) & 1;
                if (on && (gain[k] <= 0.f || age[k] > size / 2)) { age[k] = 0; onset[k] = w; }
                gain[k] = juce::jlimit(0.f, 1.f, gain[k] + (on ? ramp : -ramp));
            }
            lfo += 0.8 / sr; lfo -= std::floor(lfo);
            demonPhase += (1.0 - 0.65) / grain; demonPhase -= std::floor(demonPhase);

            for (int c = 0; c < chans; ++c)
            {
                const float in = buf.getSample(c, i);
                dry[c][(size_t) w] = in;
                if (valid && c == 0)
                {
                    if (cell != lastCell) { peaks[(size_t) cell] = 0.f; lastCell = cell; }
                    peaks[(size_t) cell] = juce::jmax(peaks[(size_t) cell].load(), std::abs(in));
                }
                float x = in;
                auto mix = [&](int k, float y) { x += gain[k] * (y - x); };

                if (gain[Stutter] > 0)
                {
                    const int len = juce::jmax(1, slice), q = age[Stutter] % len, xf = (int) (sr * 0.006);
                    float y = readAt(dry[c], onset[Stutter] + q);
                    if (age[Stutter] >= len && q < xf)   // crossfade between repeats
                    {
                        const float t = q / (float) xf;
                        y = y * t + readAt(dry[c], onset[Stutter] + len + q) * (1 - t);
                    }
                    mix(Stutter, y);
                }
                if (gain[Reverse] > 0)
                {
                    const int p = age[Reverse] % juce::jmax(1, revLen);
                    const float swell = (float) p / (float) revLen;
                    const float fade = juce::jmin(1.f, (revLen - p) / (float) (sr * 0.005));
                    mix(Reverse, readAt(dry[c], onset[Reverse] + (age[Reverse] / revLen) * revLen - p) * swell * fade);
                }
                if (gain[Tape] > 0)
                {
                    const double t = juce::jmin((double) age[Tape], beat);
                    mix(Tape, readAt(dry[c], onset[Tape] + t - t * t / (2 * beat)) * (float) (1.0 - t / beat));
                }

                wet[c][(size_t) w] = x;
                if (gain[Demon] > 0)
                {
                    float y = 0;
                    for (int h = 0; h < 2; ++h)
                    {
                        const double ph = std::fmod(demonPhase + h * 0.5, 1.0);
                        const float s = (float) std::sin(juce::MathConstants<double>::pi * ph);
                        y += readAt(wet[c], w - ph * grain) * s * s;
                    }
                    mix(Demon, std::tanh(y * 1.5f));
                }
                const float tel = lp[c].processSingleSampleRaw(hp[c].processSingleSampleRaw(x));
                mix(Phone, std::tanh(tel * 3.f) * 0.6f);
                if (gain[Doubler] > 0)
                {
                    const double ms = (c == 0 ? 18.0 : 27.0) + 2.0 * std::sin(juce::MathConstants<double>::twoPi * lfo);
                    x += gain[Doubler] * 0.7f * readAt(wet[c], w - ms * 0.001 * sr);
                }
                const float tail = readAt(echo[c], w - delay);
                echo[c][(size_t) w] = x * gain[Throw] + tail * 0.45f;
                buf.setSample(c, i, in + mixAmt.load() * (x + tail * 0.7f - in));
            }
            for (int k = 0; k < NumFx; ++k) if (gain[k] > 0) ++age[k];
            w = (w + 1) % size;
        }
    }

    void getStateInformation(juce::MemoryBlock& m) override
    {
        for (auto& c : cells) { const uint8_t v = c.load(); m.append(&v, 1); }
        const float mv = mixAmt.load(); m.append(&mv, sizeof(mv));
    }
    void setStateInformation(const void* d, int n) override
    {
        for (int i = 0; i < juce::jmin(n, numCells); ++i) cells[(size_t) i] = static_cast<const uint8_t*>(d)[i];
        if (n >= numCells + (int) sizeof(float))
        {
            float mv; std::memcpy(&mv, static_cast<const char*>(d) + numCells, sizeof(mv)); mixAmt = mv;
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "WordPaint"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 4.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
};

struct Editor : juce::AudioProcessorEditor, juce::Timer
{
    Processor& p;
    int page = 0;
    const int left = 100, top = 110, lane = 34;
    juce::TextButton prev { "< 8 bars" }, next { "8 bars >" }, clear { "Clear page" };

    juce::Slider mixSlider;

    Editor(Processor& pr) : AudioProcessorEditor(pr), p(pr)
    {
        for (auto* b : { &prev, &next, &clear }) addAndMakeVisible(b);
        prev.onClick = [this] { page = juce::jmax(0, page - 1); };
        next.onClick = [this] { page = juce::jmin(numCells / pageCells - 1, page + 1); };
        clear.onClick = [this] { for (int i = 0; i < pageCells; ++i) p.cells[(size_t) (page * pageCells + i)] = 0; };
        addAndMakeVisible(mixSlider);
        mixSlider.setRange(0.0, 100.0, 1.0);
        mixSlider.setTextValueSuffix("% mix");
        mixSlider.setValue(p.mixAmt.load() * 100.0, juce::dontSendNotification);
        mixSlider.onValueChange = [this] { p.mixAmt = (float) mixSlider.getValue() / 100.0f; };
        setSize(880, top + lane * NumFx + 10);
        startTimerHz(30);
    }
    void resized() override
    {
        mixSlider.setBounds(310, 8, 270, 24);
        prev.setBounds(600, 8, 80, 24); next.setBounds(685, 8, 80, 24); clear.setBounds(775, 8, 95, 24);
    }
    void timerCallback() override { repaint(); }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff14161f));
        const float cw = (getWidth() - left - 10) / (float) pageCells;
        g.setColour(juce::Colours::white);
        g.setFont(18.0f);
        g.drawText("WordPaint   bars " + juce::String(page * 8 + 1) + "-" + juce::String(page * 8 + 8), 10, 8, 290, 24, juce::Justification::left);
        g.setFont(13.0f);
        g.drawText("VOCAL", 10, 40, 80, 60, juce::Justification::centredLeft);
        for (int i = 0; i < pageCells; ++i)
        {
            const int c = page * pageCells + i;
            const float x = left + i * cw, h = juce::jmin(1.0f, p.peaks[(size_t) c].load()) * 60.0f;
            g.setColour(juce::Colour(0xff8fa0c0));
            g.fillRect(x + 1, 70 - h / 2, cw - 2, h + 1);
            for (int k = 0; k < NumFx; ++k)
            {
                const bool on = (p.cells[(size_t) c].load() >> k) & 1;
                g.setColour(on ? juce::Colour::fromHSV(k / 7.0f, 0.65f, 0.95f, 1.0f)
                               : juce::Colour((i / 8) % 2 ? 0xff252a39 : 0xff1e222f));
                g.fillRect(x + 0.5f, (float) (top + k * lane), cw - 1, (float) lane - 3);
            }
        }
        g.setColour(juce::Colours::white);
        for (int k = 0; k < NumFx; ++k) g.drawText(fxNames[k], 10, top + k * lane, 90, lane - 3, juce::Justification::centredLeft);
        const double col = p.playPpq.load() * 2.0 - page * pageCells;
        if (col >= 0 && col < pageCells) g.fillRect((float) (left + col * cw), 40.0f, 2.0f, (float) (getHeight() - 50));
    }

    void draw(const juce::MouseEvent& e)
    {
        const float cw = (getWidth() - left - 10) / (float) pageCells;
        const int i = (int) std::floor((e.x - left) / cw), k = (e.y - top) / lane;
        if (i < 0 || i >= pageCells || e.y < top || k >= NumFx) return;
        auto& cell = p.cells[(size_t) (page * pageCells + i)];
        if (e.mods.isRightButtonDown()) cell = (uint8_t) (cell.load() & ~(1 << k));
        else cell = (uint8_t) (cell.load() | (1 << k));
    }
    void mouseDown(const juce::MouseEvent& e) override { draw(e); }
    void mouseDrag(const juce::MouseEvent& e) override { draw(e); }
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
