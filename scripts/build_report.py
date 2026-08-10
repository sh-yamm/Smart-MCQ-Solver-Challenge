# -*- coding: utf-8 -*-
"""
BSDA2001P report -> outputs/report_23f2002777.pdf
Editorial/academic restyle: Constantia serif, Calibri labels, booktabs tables,
single restrained slate-teal accent, hairline rules, generous whitespace.
Full compliance with the Project Report Guidelines (8 sections, 3 model types
incl. mandatory Custom-DL diagram, RNN diagram, W&B training curves).
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable, KeepTogether)
from reportlab.platypus.flowables import Flowable
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ── fonts (embed Constantia + Calibri; fall back to base-14) ─────────────────
FDIR = r'C:\Windows\Fonts'
SERIF, SERIF_B, SERIF_I = 'Body', 'Body-B', 'Body-I'
SANS, SANS_B = 'Label', 'Label-B'
try:
    pdfmetrics.registerFont(TTFont(SERIF,   os.path.join(FDIR, 'constan.ttf')))
    pdfmetrics.registerFont(TTFont(SERIF_B, os.path.join(FDIR, 'constanb.ttf')))
    pdfmetrics.registerFont(TTFont(SERIF_I, os.path.join(FDIR, 'constani.ttf')))
    pdfmetrics.registerFont(TTFont(SANS,    os.path.join(FDIR, 'calibri.ttf')))
    pdfmetrics.registerFont(TTFont(SANS_B,  os.path.join(FDIR, 'calibrib.ttf')))
    pdfmetrics.registerFontFamily(SERIF, normal=SERIF, bold=SERIF_B, italic=SERIF_I, boldItalic=SERIF_B)
except Exception as e:
    print('font fallback:', e)
    SERIF, SERIF_B, SERIF_I = 'Times-Roman', 'Times-Bold', 'Times-Italic'
    SANS, SANS_B = 'Helvetica', 'Helvetica-Bold'

# ── palette (ink + one restrained accent) ────────────────────────────────────
INK    = colors.HexColor('#1C1B18')
ACCENT = colors.HexColor('#2B4A47')   # dark slate-teal
OCHRE  = colors.HexColor('#9A7A3C')   # muted second-series / warm counterpoint
GREY   = colors.HexColor('#6B6660')
RULE   = colors.HexColor('#D7D2CA')
GRIDC  = colors.HexColor('#E7E3DC')
TINT   = colors.HexColor('#EEF1F0')   # faint teal wash (best row only)
WHITE  = colors.white

W, H = A4
ML = MR = 2.15 * cm
MT = MB = 2.25 * cm
TW = W - ML - MR
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(_ROOT, 'outputs', 'report_23f2002777.pdf')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=ML, rightMargin=MR,
                        topMargin=MT, bottomMargin=MB,
                        title='Smart MCQ Solver - BSDA2001P Report', author='23f2002777')

def St(n, **k): return ParagraphStyle(n, **k)
EYEBROW = St('eb', fontName=SANS, fontSize=7.5, leading=10, textColor=GREY, alignment=TA_CENTER, spaceAfter=3)
TITLE   = St('ti', fontName=SERIF_B, fontSize=20, leading=24, textColor=INK, alignment=TA_CENTER, spaceAfter=4)
SUBT    = St('sb', fontName=SERIF_I, fontSize=10.5, leading=14, textColor=GREY, alignment=TA_CENTER)
MLBL    = St('mlb', fontName=SANS, fontSize=6.4, leading=8.5, textColor=GREY, alignment=TA_CENTER)
MVAL    = St('mv', fontName=SERIF_B, fontSize=8.2, leading=11, textColor=INK, alignment=TA_CENTER)
MBEST   = St('mbe', fontName=SERIF_B, fontSize=8.2, leading=11, textColor=ACCENT, alignment=TA_CENTER)
ALBL    = St('alb', fontName=SANS_B, fontSize=7, leading=9, textColor=ACCENT, spaceAfter=4)
ABODY   = St('ab', fontName=SERIF, fontSize=9, leading=14, textColor=INK, alignment=TA_JUSTIFY)
SECN    = St('secn', fontName=SERIF_B, fontSize=11.5, leading=14, textColor=INK, spaceBefore=12, spaceAfter=2)
SUB     = St('su', fontName=SERIF_B, fontSize=9, leading=12, textColor=INK, spaceBefore=7, spaceAfter=2)
BODY    = St('bo', fontName=SERIF, fontSize=9.3, leading=13.8, textColor=INK, spaceAfter=4, alignment=TA_JUSTIFY)
BULLET  = St('bl', fontName=SERIF, fontSize=9.3, leading=13.4, textColor=INK, spaceAfter=2.5, leftIndent=13, firstLineIndent=-9)
SMALL   = St('sml', fontName=SERIF, fontSize=7.7, leading=10.8, textColor=GREY, spaceAfter=2)
CAP     = St('cap', fontName=SERIF_I, fontSize=7.3, leading=9.6, textColor=GREY, alignment=TA_CENTER, spaceBefore=3, spaceAfter=3)
TH      = St('th', fontName=SANS_B, fontSize=7.8, leading=10, textColor=INK, alignment=TA_LEFT)
THC     = St('thc', fontName=SANS_B, fontSize=7.8, leading=10, textColor=INK, alignment=TA_CENTER)
TD      = St('td', fontName=SERIF, fontSize=8.4, leading=11, textColor=INK, alignment=TA_LEFT)
TDC     = St('tdc', fontName=SERIF, fontSize=8.4, leading=11, textColor=INK, alignment=TA_CENTER)
TDB     = St('tdb', fontName=SERIF_B, fontSize=8.4, leading=11, textColor=ACCENT, alignment=TA_LEFT)
TDBC    = St('tdbc', fontName=SERIF_B, fontSize=8.4, leading=11, textColor=ACCENT, alignment=TA_CENTER)
SNUM    = St('snum', fontName=SERIF_B, fontSize=13, leading=15, textColor=ACCENT, alignment=TA_CENTER)
SDSC    = St('sdsc', fontName=SANS, fontSize=6.4, leading=8.3, textColor=GREY, alignment=TA_CENTER)

def sp(h=5): return Spacer(1, h)
def hr(t=0.5, c=RULE): return HRFlowable(width='100%', thickness=t, color=c, spaceBefore=0, spaceAfter=0)
def sect(num, title):
    return KeepTogether([sp(4),
        Paragraph(f'<font color="#2B4A47">{num}</font>&nbsp;&nbsp;{title}', SECN),
        hr(0.7, INK), sp(3)])
def sub(num, title):
    return Paragraph(f'<font color="#2B4A47">{num}</font>&nbsp;&nbsp;{title}', SUB)
def p(t): return Paragraph(t, BODY)
def li(t): return Paragraph('\u2013\u2002' + t, BULLET)   # en-dash bullet

# booktabs: rules only (no fills, no verticals), optional tinted best row
def book(rows, widths, best=None):
    st = [('LINEABOVE',(0,0),(-1,0),1.0,INK),
          ('LINEBELOW',(0,0),(-1,0),0.5,GREY),
          ('LINEBELOW',(0,-1),(-1,-1),1.0,INK),
          ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
          ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
          ('VALIGN',(0,0),(-1,-1),'MIDDLE')]
    if best is not None:
        st += [('BACKGROUND',(0,best),(-1,best),TINT)]
    return Table(rows, colWidths=widths, style=TableStyle(st))

# ── W&B curve data ───────────────────────────────────────────────────────────
BILSTM_VAL  = [.594,.6392,.7535,.805,.867,.875,.8812,.9087,.9184,.9317,.9344,.9371,.9344,.9371,.9371]
ATTN_VAL    = [.5851,.6817,.7473,.8227,.8777,.9016,.9176,.9362,.9371,.9539,.9645,.9592,.9592,.9619]
BILSTM_LOSS = [1.5949,1.4126,1.1584,1.0084,.8371,.7216,.6912,.5587,.4712,.4233,.3801,.365,.3213,.3762,.3062]
ATTN_LOSS   = [1.5973,1.3809,1.109,.9692,.7737,.6533,.5405,.4293,.3978,.3526,.2917,.3077,.279,.2466]

# ── custom flowables (quiet, hairline) ───────────────────────────────────────
class ArchDiagram(Flowable):
    def __init__(self, boxes, width, box_h=30, gap=15):
        Flowable.__init__(self); self.boxes=boxes; self.width=width
        self.box_h=box_h; self.gap=gap
        self.height=len(boxes)*box_h + (len(boxes)-1)*gap
    def draw(self):
        c=self.canv; bw=min(self.width, 372); x=(self.width-bw)/2; n=len(self.boxes)
        for i,(l1,l2,hl) in enumerate(self.boxes):
            y=self.height-(i+1)*self.box_h-i*self.gap
            c.setFillColor(WHITE); c.setStrokeColor(ACCENT if hl else RULE)
            c.setLineWidth(1.1 if hl else 0.7)
            c.roundRect(x, y, bw, self.box_h, 2, stroke=1, fill=1)
            c.setFillColor(ACCENT if hl else INK); c.setFont(SERIF_B, 8)
            if l2:
                c.drawCentredString(x+bw/2, y+self.box_h-11.5, l1)
                c.setFillColor(GREY); c.setFont(SANS, 6.6)
                c.drawCentredString(x+bw/2, y+5, l2)
            else:
                c.drawCentredString(x+bw/2, y+self.box_h/2-3, l1)
            if i<n-1:
                ax=x+bw/2; c.setStrokeColor(GREY); c.setLineWidth(0.7)
                c.line(ax, y, ax, y-self.gap+4)
                c.line(ax, y-self.gap+4, ax-2.3, y-self.gap+7.6)
                c.line(ax, y-self.gap+4, ax+2.3, y-self.gap+7.6)

class DualCurves(Flowable):
    def __init__(self, width, height=134):
        Flowable.__init__(self); self.width=width; self.height=height
    def _chart(self, c, x0, y0, w, h, s1, s2, ymin, ymax, ticks, title):
        c.setFillColor(INK); c.setFont(SANS_B, 7)
        c.drawCentredString(x0+w/2, y0+h+6, title)
        c.setStrokeColor(GRIDC); c.setLineWidth(0.4)
        for v in ticks:
            gy=y0+(v-ymin)/(ymax-ymin)*h; c.line(x0, gy, x0+w, gy)
            c.setFillColor(GREY); c.setFont(SANS, 5.6); c.drawRightString(x0-3, gy-2, f'{v:.2f}')
        nmax=max(len(s1), len(s2))
        for ep in [1,5,10,nmax]:
            gx=x0+(ep-1)/(nmax-1)*w
            c.setFillColor(GREY); c.setFont(SANS, 5.6); c.drawCentredString(gx, y0-8, str(ep))
        c.drawCentredString(x0+w/2, y0-15.5, 'epoch')
        # axes (left + bottom only)
        c.setStrokeColor(INK); c.setLineWidth(0.6)
        c.line(x0, y0, x0, y0+h); c.line(x0, y0, x0+w, y0)
        def plot(series, col, dash=None):
            n=len(series); c.setStrokeColor(col); c.setLineWidth(1.4)
            c.setDash(dash or []); path=c.beginPath()
            for i,v in enumerate(series):
                px=x0+i/(n-1)*w; py=y0+(v-ymin)/(ymax-ymin)*h
                (path.moveTo if i==0 else path.lineTo)(px, py)
            c.drawPath(path, stroke=1, fill=0); c.setDash([])
        plot(s1, ACCENT); plot(s2, OCHRE)
    def draw(self):
        c=self.canv; padL=28; padR=6; padT=15; padB=21; mid=30
        cw=(self.width-mid)/2-padL-padR; ch=self.height-padT-padB
        self._chart(c, padL, padB, cw, ch, BILSTM_VAL, ATTN_VAL, 0.5,1.0,[0.6,0.8,1.0],'Validation MAP@3')
        self._chart(c, self.width/2+mid/2+padL-6, padB, cw, ch, BILSTM_LOSS, ATTN_LOSS, 0.0,1.7,[0.5,1.0,1.5],'Training loss')
        lx=self.width/2-60; ly=1
        c.setStrokeColor(ACCENT); c.setLineWidth(1.6); c.line(lx, ly+2.5, lx+12, ly+2.5)
        c.setFillColor(INK); c.setFont(SANS, 6.6); c.drawString(lx+15, ly, 'Bi-LSTM (RNN)')
        c.setStrokeColor(OCHRE); c.setLineWidth(1.6); c.line(lx+78, ly+2.5, lx+90, ly+2.5)
        c.setFillColor(INK); c.drawString(lx+93, ly, 'Attention Bi-LSTM')

class AnswerBars(Flowable):
    def __init__(self, width, height=76):
        Flowable.__init__(self); self.width=width; self.height=height
        self.data=[('A',19.0),('B',24.5),('C',21.0),('D',18.5),('E',17.0)]
    def draw(self):
        c=self.canv; padL=20; padB=13; padT=8; w=self.width*0.50-padL
        h=self.height-padB-padT; x0=padL; y0=padB; mx=28
        c.setStrokeColor(GRIDC); c.setLineWidth(0.4)
        for v in [10,20]:
            gy=y0+v/mx*h; c.line(x0,gy,x0+w,gy)
            c.setFillColor(GREY); c.setFont(SANS,5.6); c.drawRightString(x0-3,gy-2,str(v))
        c.setStrokeColor(INK); c.setLineWidth(0.6); c.line(x0,y0,x0+w,y0)
        bw=w/len(self.data)*0.56
        for i,(lab,val) in enumerate(self.data):
            bx=x0+i*(w/len(self.data))+(w/len(self.data)-bw)/2; bh=val/mx*h
            c.setFillColor(ACCENT if lab=='B' else colors.HexColor('#B9C4C2'))
            c.rect(bx, y0, bw, bh, fill=1, stroke=0)
            c.setFillColor(GREY); c.setFont(SANS,6.2); c.drawCentredString(bx+bw/2, y0-8, lab)
            c.setFillColor(INK); c.setFont(SANS_B,5.6); c.drawCentredString(bx+bw/2, y0+bh+2, f'{val:.0f}')
        c.setFillColor(GREY); c.setFont(SERIF_I,7.2)
        c.drawString(x0+w+16, y0+h*0.62, 'Answer-letter distribution (%).')
        c.drawString(x0+w+16, y0+h*0.34, 'B is over-represented (24.5%) - a mild')
        c.drawString(x0+w+16, y0+h*0.08, 'position bias, corrected in augmentation.')

def stat_cell(v, d):
    return Table([[Paragraph(v, SNUM)],[Paragraph(d, SDSC)]],
                 style=TableStyle([('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('ALIGN',(0,0),(-1,-1),'CENTER')]))
def stat_row(cells):
    return Table([cells], colWidths=[TW/len(cells)]*len(cells),
        style=TableStyle([('LINEBEFORE',(1,0),(-1,-1),0.5,RULE),
            ('LINEABOVE',(0,0),(-1,0),0.7,RULE),('LINEBELOW',(0,0),(-1,-1),0.7,RULE),
            ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),
            ('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0)]))

def on_page(cv, d):
    cv.saveState(); cv.setStrokeColor(RULE); cv.setLineWidth(0.4)
    cv.line(ML, 1.55*cm, W-MR, 1.55*cm)
    cv.setFillColor(GREY); cv.setFont(SANS, 7)
    cv.drawString(ML, 1.12*cm, 'BSDA2001P  ·  Introduction to Deep Learning & GenAI Project  ·  23f2002777')
    cv.drawRightString(W-MR, 1.12*cm, str(d.page))
    cv.restoreState()

story=[]
# ── masthead ─────────────────────────────────────────────────────────────────
story += [sp(2),
  Paragraph('B S D A 2 0 0 1 P&nbsp;&nbsp;·&nbsp;&nbsp;I N T R O D U C T I O N &nbsp;T O &nbsp;D E E P &nbsp;L E A R N I N G &nbsp;&amp; &nbsp;G E N A I', EYEBROW),
  sp(7), Paragraph('Smart MCQ Solver', TITLE),
  Paragraph('From Bag-of-Words and RNNs to a LoRA Fine-Tuned Transformer Ensemble', SUBT),
  sp(9), hr(1.1, ACCENT), sp(5)]
def mcell(l,v,st=MVAL): return [Paragraph(l,MLBL), Paragraph(v,st)]
story.append(Table([[mcell('STUDENT','Shyam  ·  23f2002777'),
                     mcell('COMPETITION','Smart MCQ Solver (Kaggle)'),
                     mcell('BEST SCORE','0.7556 MAP@3', MBEST),
                     mcell('CUTOFF','0.73  (cleared)')]],
    colWidths=[TW/4]*4, style=TableStyle([('LINEBEFORE',(1,0),(3,-1),0.5,RULE),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),('VALIGN',(0,0),(-1,-1),'TOP')])))
story += [sp(3), hr(0.5), sp(11)]

# ── Abstract ─────────────────────────────────────────────────────────────────
story += [hr(0.7, ACCENT), sp(6), Paragraph('ABSTRACT', ALBL),
  Paragraph(
  'This report presents an end-to-end solution to the Smart MCQ Solver Challenge - ranking the '
  'top-3 correct answers for five-option multiple-choice questions, scored by MAP@3. Eight models '
  'were built across the three required families: a from-scratch <b>bag-of-words baseline</b> '
  '(TF-IDF, 0.2962), pretrained <b>sentence-transformer and cross-encoder</b> rerankers with a '
  'Retrieval-Augmented Generation pipeline (0.6600), a custom <b>attention Bi-LSTM</b> (0.7382) and '
  'a <b>Bi-LSTM RNN</b> (0.7419) trained from scratch, and a <b>LoRA fine-tuned DeBERTa-v3</b> '
  '5-fold ensemble that achieves the best score of <b>0.7556</b>. Key findings: boilerplate '
  'deduplication (2,000 to 940 unique) was critical to honest evaluation; a cross-entropy ranking '
  'loss over the five options beats independent binary scoring; additive attention improves the '
  'RNN validation MAP@3 by +0.027; and LoRA (0.47% trainable parameters) specialises a 186M-'
  'parameter transformer on ~940 examples without over-fitting. All runs were tracked in '
  'Weights &amp; Biases; the fine-tuned ensemble clears the 0.73 cutoff.', ABODY),
  sp(6), hr(0.7, ACCENT), sp(11)]

# ── 1. Introduction ──────────────────────────────────────────────────────────
story.append(sect('1','Introduction'))
story.append(sub('1.1','Problem Statement'))
story.append(p('The Kaggle Smart MCQ Solver Challenge requires predicting the three most likely correct '
  'answers, in ranked order, from options A-E for each question. The metric is <b>MAP@3</b>: a correct '
  'answer ranked first scores 1.000, second 0.500, third 0.333, and 0 if outside the top three. The '
  'dataset has 2,000 training and 500 test questions, each a prompt with five candidate answers, '
  'exactly one correct.'))
story.append(sub('1.2','Project Objectives'))
for t in ['Build the three required model families (fine-tuned transformer, custom deep-learning, RNN) '
          'plus classical and retrieval baselines for context.',
          'Exceed the 0.73 MAP@3 cutoff and master Hugging Face, PyTorch, LoRA and Weights &amp; Biases.',
          'Analyse the trade-offs between architectures and extract actionable insights.']:
    story.append(li(t))
story.append(sub('1.3','Report Structure'))
story.append(p('Section 2 describes the dataset, EDA and preprocessing; Section 3 the tokenisation '
  'strategy; Section 4 the three model families and their design; Section 5 the comparative '
  'performance with training curves; Section 6 concludes with learnings and future work.'))

# ── 2. Dataset & Preprocessing ───────────────────────────────────────────────
story.append(sect('2','Dataset & Preprocessing'))
story.append(sub('2.1','Dataset Description'))
story.append(p('Each row provides a natural-language <i>prompt</i> and five answer texts (A-E); the '
  'training split adds the correct letter. Prompts span many domains (science, history, general '
  'knowledge). Distractors are crafted to be topically plausible, so surface keyword overlap is a '
  'weak signal - the correct option often shares <i>fewer</i> words with the prompt than the wrong ones.'))
story.append(sub('2.2','Exploratory Data Analysis'))
story.append(stat_row([stat_cell('53%','Duplicate prompts before dedup'),
                       stat_cell('940','Unique questions after dedup'),
                       stat_cell('B / 24.5%','Most frequent answer letter')]))
story.append(sp(2))
story.append(stat_row([stat_cell('+21 chars','Correct options longer than wrong'),
                       stat_cell('83.8%','Test prompts seen in train'),
                       stat_cell('13.8','Mean prompt length (words)')]))
story.append(sp(6))
story.append(AnswerBars(TW))
story.append(Paragraph('Figure 1.  Answer-letter distribution shows a mild B-position bias, corrected during augmentation.', CAP))
story.append(sub('2.3','Preprocessing'))
story.append(li('<b>Boilerplate removal</b> - five regex patterns strip interchangeable prefix/suffix wrappers '
  '(e.g. "Which of the following is correct?") via <font face="'+SANS+'" size="8">strip_prompt()</font>.'))
story.append(li('<b>Deduplication</b> - exact-match on the cleaned prompt reduces 2,000 to 940 unique questions, '
  'preventing memorised repeats from inflating scores.'))
story.append(li('<b>Text normalisation</b> - lowercasing and whitespace clean-up for the non-transformer models.'))
story.append(sub('2.4','Data Augmentation'))
story.append(li('<b>Hard-negative mining</b> - SBERT + FAISS retrieves the 5 nearest questions; their correct '
  'answers replace 2 of the 4 wrong options across 3 augmented passes (aug_factor = 3).'))
story.append(li('<b>Option-order shuffling</b> - each pass reassigns which letter is correct, breaking the B-bias.'))

# ── 3. Tokenisation ──────────────────────────────────────────────────────────
story.append(sect('3','Tokenisation Strategy'))
story.append(sub('3.1','Primary Tokeniser (best model)'))
story.append(p('The best model uses the <b>SentencePiece</b> tokeniser (Unigram LM) of '
  '<font face="'+SANS+'" size="8">microsoft/deberta-v3-base</font> - a 128k sub-word vocabulary that operates '
  'directly on raw Unicode. <b>Justification.</b> Sub-word tokenisation gracefully handles the rare, domain-'
  'specific terminology in MCQ options (out-of-vocabulary words split into known pieces), which a '
  'whitespace vocabulary would collapse to a single UNK token and lose.'))
story.append(sub('3.2','Implementation Details'))
story.append(p('Each (prompt, option) pair is encoded jointly with Hugging Face '
  '<font face="'+SANS+'" size="8">AutoTokenizer</font>, batch-processed with dynamic padding and '
  'truncation to 256 tokens; the five options of a question are scored in one batched forward pass on GPU.'))
story.append(sub('3.3','Experimental Comparison'))
story.append(book([
  [Paragraph('Tokeniser',TH), Paragraph('Used by',TH), Paragraph('Vocab',THC), Paragraph('Sub-word',THC)],
  [Paragraph('SentencePiece',TD), Paragraph('DeBERTa-v3 (best)',TD), Paragraph('128k',TDC), Paragraph('Yes',TDC)],
  [Paragraph('WordPiece (internal)',TD), Paragraph('SBERT / Cross-encoder',TD), Paragraph('30k',TDC), Paragraph('Yes',TDC)],
  [Paragraph('Whitespace vocab',TD), Paragraph('Bi-LSTM / Attention Bi-LSTM',TD), Paragraph('3.8k',TDC), Paragraph('No',TDC)],
  [Paragraph('TfidfVectorizer',TD), Paragraph('TF-IDF / LSA baselines',TD), Paragraph('~15k',TDC), Paragraph('No',TDC)]],
  [TW*0.28, TW*0.34, TW*0.19, TW*0.19]))

# ── 4. Modelling ─────────────────────────────────────────────────────────────
story.append(sect('4','Modelling & Experimentation'))
story.append(p('<b>Baseline context.</b> Before the three required models we established a progression of '
  'baselines: TF-IDF cosine (0.2962) and LSA (0.286) capture only word overlap; a pretrained SBERT '
  'bi-encoder (~0.42) and a cross-encoder reranker (0.4631) add semantics; and a Retrieval-Augmented '
  'Generation pipeline feeding k=7 retrieved Q&amp;A as context reaches 0.6600 - the largest single jump.'))
story.append(sub('4.1','Model 1  -  Fine-Tuned Transformer: DeBERTa-v3-base + LoRA'))
story.append(p('<b>Architecture.</b> DeBERTa-v3 (He et al., 2021; card '
  '<font face="'+SANS+'" size="8">microsoft/deberta-v3-base</font>) improves BERT with <i>disentangled '
  'attention</i> - separate content and position embeddings whose attention is computed from all four '
  'content/position cross-terms - and an <i>enhanced mask decoder</i>. Version 3 is pretrained ELECTRA-'
  'style (replaced-token detection), a denser signal than masked-LM. Spec: 186M params, 12 layers, 768 hidden.'))
story.append(p('<b>Salient points.</b> Disentangled attention gives explicit relative-position reasoning, '
  'useful when a late qualifier or negation flips an option\'s meaning; joint (prompt, option) encoding lets '
  'self-attention model their interaction directly.'))
story.append(p('<b>Fine-tuning strategy.</b> Parameter-efficient <b>LoRA</b> (Hu et al., 2022) adds rank-16 '
  'adapters (alpha = 32) to the query/key/value projections - 884,736 trainable params (0.47%); the '
  'backbone stays frozen and the classifier and pooler heads train in full. Loss is <b>cross-entropy '
  'over the five option logits</b> (they compete, matching MAP@3). Optimiser AdamW, linear warm-up + cosine '
  'decay, up to 15 epochs with early stopping. A <b>5-fold</b> model averages raw logits at inference. '
  '<b>Best Kaggle MAP@3: 0.7556.</b>'))
story.append(sub('4.2','Model 2  -  Custom Deep-Learning Model: Attention Bi-LSTM'))
story.append(p('<b>Architecture.</b> A from-scratch scorer that replaces the RNN\'s mean-pool with '
  'learned <b>Bahdanau additive attention</b> over the Bi-LSTM hidden states (Figure 2).'))
story.append(ArchDiagram([
  ('Input: "prompt [SEP] option"  (x5 options, scored independently)', '', False),
  ('Embedding (vocab 3.8k, dim 128) + Dropout 0.3', '', False),
  ('2-layer Bi-LSTM (128 units/direction -> 256-d states h_1..h_L)', '', False),
  ('Additive attention:  e_t = tanh(W h_t);  a = softmax(e), PAD -> -inf;  context = sum a_t h_t', 'learned focus on discriminating tokens (replaces mean-pool)', True),
  ('Dropout 0.3 -> Linear(256 -> 1)  =>  scalar score', '', False),
  ('Stack 5 scores -> CrossEntropy(correct index)', '', False)], TW))
story.append(Paragraph('Figure 2.  Attention Bi-LSTM (custom deep-learning model); the attention block is the design contribution.', CAP))
story.append(p('<b>Salient points.</b> Mean-pooling weights every token equally, diluting the one phrase that '
  'distinguishes an option; attention learns to concentrate on discriminating tokens and masks PAD positions. '
  'This lifts validation MAP@3 from 0.9371 to 0.9645. <b>Kaggle MAP@3: 0.7382.</b>'))
story.append(sub('4.3','Model 3  -  RNN-Based Model: Bidirectional LSTM'))
story.append(p('<b>Architecture.</b> The same embedding + 2-layer Bi-LSTM backbone with <b>masked mean-pooling</b> '
  'over the hidden states (Figure 3).'))
story.append(ArchDiagram([
  ('Input: "prompt [SEP] option"', '', False),
  ('Embedding (vocab 3.8k, dim 128)', '', False),
  ('2-layer Bidirectional LSTM  ->  (L, 256) hidden states', '', False),
  ('Masked mean-pool:  pool = sum(h_t . mask_t) / sum(mask_t)', 'ignores PAD; both directions summarise the option', True),
  ('Dropout 0.3 -> Linear(256 -> 1) -> CrossEntropy over 5', '', False)], TW))
story.append(Paragraph('Figure 3.  Bidirectional LSTM (RNN) scorer with masked mean-pooling.', CAP))
story.append(p('<b>Salient points.</b> MCQ options are short sequences where meaning depends on context '
  '(negations, qualifiers); a <b>bidirectional</b> LSTM encodes both left-to-right and right-to-left '
  'context per token, so a late "not" is correctly bound to the phrase it modifies. Trained 15 epochs; '
  'validation MAP@3 0.9371, <b>Kaggle MAP@3: 0.7419.</b>'))

# ── 5. Performance ───────────────────────────────────────────────────────────
story.append(sect('5','Performance & Comparative Analysis'))
story.append(sub('5.1','Evaluation Metrics'))
story.append(p('The primary metric is <b>MAP@3</b> (competition). For cross-model comparison we also report '
  '<b>top-1 accuracy</b> and <b>macro-F1</b> over the five answer classes. On a held-out validation split the '
  'family ordering is TF-IDF (acc 0.18, F1 0.17) &lt; SBERT (0.30 / 0.29) &lt; fine-tuned DeBERTa (&gt;0.99) - note the '
  'transformer\'s validation is optimistic as it overlaps its training folds; the Kaggle test is the honest measure.'))
story.append(sub('5.2','Training Performance (Weights & Biases logs)'))
story.append(DualCurves(TW))
story.append(Paragraph('Figure 4.  W&amp;B training curves for the two from-scratch models: validation MAP@3 rises to '
  '0.96-0.97 while training loss falls to ~0.3; attention converges higher than mean-pool.', CAP))
story.append(KeepTogether([
  sub('5.3','Comparative Report'),
  book([
    [Paragraph('#',THC), Paragraph('Model',TH), Paragraph('Type',TH), Paragraph('Val MAP@3',THC), Paragraph('Kaggle MAP@3',THC)],
    [Paragraph('1',TDC), Paragraph('TF-IDF + cosine',TD), Paragraph('from scratch (lexical)',TD), Paragraph('\u2013',TDC), Paragraph('0.2962',TDC)],
    [Paragraph('2',TDC), Paragraph('LSA (TruncatedSVD)',TD), Paragraph('from scratch (lexical)',TD), Paragraph('\u2013',TDC), Paragraph('0.2864',TDC)],
    [Paragraph('3',TDC), Paragraph('SBERT all-MiniLM-L6-v2',TD), Paragraph('pretrained bi-encoder',TD), Paragraph('\u2013',TDC), Paragraph('~0.42',TDC)],
    [Paragraph('4',TDC), Paragraph('Cross-encoder reranker',TD), Paragraph('pretrained',TD), Paragraph('\u2013',TDC), Paragraph('0.4631',TDC)],
    [Paragraph('5',TDC), Paragraph('RAG + cross-encoder (k=7)',TD), Paragraph('pretrained + retrieval',TD), Paragraph('\u2013',TDC), Paragraph('0.6600',TDC)],
    [Paragraph('6',TDC), Paragraph('Bi-LSTM',TD), Paragraph('RNN (from scratch)',TD), Paragraph('0.9371',TDC), Paragraph('0.7419',TDC)],
    [Paragraph('7',TDC), Paragraph('Attention Bi-LSTM',TD), Paragraph('custom DL (from scratch)',TD), Paragraph('0.9645',TDC), Paragraph('0.7382',TDC)],
    [Paragraph('8',TDBC), Paragraph('DeBERTa-v3 + LoRA (5-fold)',TDB), Paragraph('fine-tuned transformer',TDB), Paragraph('\u2013',TDBC), Paragraph('0.7556',TDBC)]],
    [TW*0.06, TW*0.31, TW*0.31, TW*0.16, TW*0.16], best=8),
  Paragraph('Trade-offs: the RNNs train in minutes on CPU and already clear 0.73, but the transformer '
    'ensemble is best despite far higher compute; RAG needs no training yet reaches 0.66.', CAP)]))
story.append(sub('5.4','Kaggle Performance'))
story.append(p('Final leaderboard score <b>0.7556 MAP@3</b> (5-fold DeBERTa-v3 ensemble), clearing the '
  '0.73 qualifying cutoff. All eight runs are logged under the W&amp;B project '
  '<font face="'+SANS+'" size="8">23f2002777-t22026</font>.'))

# ── 6. Conclusion ────────────────────────────────────────────────────────────
story.append(sect('6','Conclusion & Future Work'))
story.append(sub('6.1','Key Learnings'))
for t in ['<b>Deduplication is foundational</b> - 53% of rows were repeats; skipping it inflates metrics and '
          'rewards memorisation.',
          '<b>Loss must match the metric</b> - cross-entropy ranking over the five options mirrors MAP@3 and beat '
          'independent binary scoring across every trainable model.',
          '<b>Architecture vs cost</b> - a from-scratch Bi-LSTM already clears 0.73 in minutes; the transformer '
          'adds ~0.014 for far more compute, and RAG rivals it with zero training.',
          '<b>Parameter-efficient fine-tuning works</b> - LoRA at 0.47% trainable params fine-tunes 186M weights '
          'on ~940 examples with no catastrophic forgetting.']:
    story.append(li(t))
story.append(sub('6.2','Challenges Faced'))
for t in ['<b>Val-vs-test gap</b> - ~84% train/test prompt overlap made validation MAP@3 (0.93-0.99) far exceed '
          'Kaggle (~0.75); we relied on the leaderboard, not validation, to choose models.',
          '<b>Small data, large model</b> - full fine-tuning over-fit instantly, resolved with LoRA and augmentation.',
          '<b>R-Drop</b> at alpha = 0.5 hurt (0.7548 to 0.7506); the recommended alpha = 0.1 was left for future work.']:
    story.append(li(t))
story.append(sub('6.3','Areas for Improvement'))
for t in ['R-Drop at alpha = 0.1 and calibrated rank-blending across all three model families.',
          'Deploy the ensemble as a Streamlit/Gradio app on Hugging Face Spaces.']:
    story.append(li(t))

# ── 7. References ────────────────────────────────────────────────────────────
story.append(sect('7','References'))
refs=['He, P., Gao, J., & Chen, W. (2021). DeBERTa-v3: Improving DeBERTa using ELECTRA-Style Pre-Training with '
      'Gradient-Disentangled Embedding Sharing. <i>arXiv:2111.09543</i>.',
      'Hu, E., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. <i>ICLR 2022</i>.',
      'Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. <i>NeurIPS 2020</i>.',
      'Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. <i>EMNLP 2019</i>.',
      'Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. <i>ICLR 2015</i>.',
      'Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. <i>EMNLP 2020 (Demo)</i>.']
for i,r in enumerate(refs,1):
    story.append(Paragraph(f'[{i}]\u2002{r}', SMALL)); story.append(sp(2))

doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print('PDF written ->', OUT)
