"""Frozen rendering and deletion-only inverse map for the SE visible-text window."""
import re
from html.parser import HTMLParser
from text_ops import clean,window

HEADER=r'(?m)^[ \t]*#{1,6}[ \t]+'
LIST=r'(?m)^[ \t]*(?:[-*•]|[0-9]+[.)])[ \t]+'
ITALIC=r'\*(?=\S)([^*]*?\S)\*'

class Markdown(HTMLParser):
    """Render visible data, never tag attributes. Collapse HTML text whitespace."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts=[]
        self.lists=[]
        self.ignore=0
    def newline(self,n):
        if not self.parts:return
        self.parts[-1]=self.parts[-1].rstrip(' ')
        if not self.parts[-1]:self.parts.pop()
        if not self.parts:return
        prev=self.parts[-1]
        if prev.endswith(('- ','. ')) and n==2 and self.lists:return
        have=len(prev)-len(prev.rstrip('\n'))
        self.parts[-1]+='\n'*max(0,n-have)
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style'):self.ignore+=1
        if self.ignore:return
        if tag in ('ol','ul'):
            self.newline(1 if self.lists else 2)
            self.lists.append(0 if tag=='ol' else None)
        elif tag=='li':
            self.newline(1)
            prefix='- '
            if self.lists and self.lists[-1] is not None:
                self.lists[-1]+=1
                prefix=f'{self.lists[-1]}. '
            self.parts.append(prefix)
        elif tag in ('p','div','hr','section'):
            if not(self.lists and self.parts and re.fullmatch(r'(?:-|\d+\.) ',self.parts[-1])):
                self.newline(2)
        elif re.fullmatch('h[1-6]',tag):
            self.newline(2)
            self.parts.append('#'*int(tag[1])+' ')
        elif tag=='br':self.newline(1)
        elif tag in ('strong','b'):self.parts.append('**')
        elif tag in ('i','em'):self.parts.append('*')
    def handle_endtag(self,tag):
        if tag in ('script','style'):self.ignore=max(0,self.ignore-1)
        if self.ignore:return
        if tag in ('ol','ul') and self.lists:
            self.lists.pop()
            self.newline(1 if self.lists else 2)
        elif tag in ('p','div','section') or re.fullmatch('h[1-6]',tag):
            self.newline(1 if self.lists else 2)
        elif tag=='li':self.newline(1)
        elif tag in ('strong','b'):self.parts.append('**')
        elif tag in ('i','em'):self.parts.append('*')
        elif tag in ('td','th','tr'):self.parts.append(' ')
    def handle_data(self,s):
        if self.ignore:return
        s=re.sub(r'[ \t\n\r\f]+',' ',s)
        if not self.parts or self.parts[-1].endswith((' ','\n')):s=s.lstrip(' ')
        if s:self.parts.append(s)

def render(html):
    p=Markdown()
    p.feed(html)
    p.close()
    return ''.join(p.parts).strip()

def clean_with_offsets(raw):
    s=raw
    pos=list(range(len(s)))
    for regex,groups in [(HEADER,()),(LIST,()),(r'\*\*',()),('__',()),(ITALIC,(1,)),
                         (r'(\r?\n)(\r?\n)(?:\r?\n)+',(1,2))]:
        new=[]; end=0
        for m in re.finditer(regex,s):
            new.extend(pos[end:m.start()])
            for group in groups:new.extend(pos[m.start(group):m.end(group)])
            end=m.end()
        new.extend(pos[end:])
        pos=new
        s=''.join(raw[i] for i in pos)
    start=len(s)-len(s.lstrip())
    s=s.strip()
    assert clean(raw)[0]==s
    return s,pos[start:start+len(s)]

def anchor(raw):
    s,pos=clean_with_offsets(raw)
    w=window(s,150)
    if not w:return None
    end=pos[len(w)-1]+1
    while end<len(raw) and not raw[end].isspace():end+=1
    assert len(w)==len(pos) or pos[len(w)]>=end
    pre=raw[:end]
    # A closing marker outside the window can affect clean(prefix). The full
    # source offset map, not a second cleaning of that prefix, defines content.
    return pre,w,dict(raw_end=end,raw_words=len(pre.split()),removed_chars=end-len(w),
                      cross_boundary=int(clean(pre)[0]!=w),raw_last_keep=pos[len(w)-1])

def features(x):
    return dict(newline=int('\n' in x),paragraph=int('\n\n' in x),lines=x.count('\n'),
                headers=len(re.findall(HEADER,x)),lists=len(re.findall(LIST,x)),
                bold=x.count('**')+x.count('__'),italic=len(re.findall(ITALIC,x.replace('**',''))),
                marked=int(clean(x)[0]!=x))
