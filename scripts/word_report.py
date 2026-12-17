"""Typeset the Markdown with the original DOCX parts, heading numbering and MathType OLE."""
import argparse
import io
import json
import posixpath
import re
import struct
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as ET
from PIL import Image, ImageDraw, ImageFont
import olefile

ROOT = Path(__file__).resolve().parents[1]
TITLE = "单目深度估计技术报告"
TEMPLATE = ROOT.parent / "点云分类/机器学习点云分类技术报告.docx"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

def xml(element):
    return ET.tostring(element, encoding="UTF-8", xml_declaration=True, standalone=True)

class Template:
    def __init__(self, pages):
        with ZipFile(TEMPLATE) as archive:
            self.parts = {p:archive.read(p) for p in archive.namelist()}
        self.doc = ET.fromstring(self.parts["word/document.xml"])
        self.ns = dict(self.doc.nsmap, a="http://schemas.openxmlformats.org/drawingml/2006/main")
        self.body = self.doc.find("w:body", self.ns)
        self.original = list(self.body)
        self.rels = ET.fromstring(self.parts["word/_rels/document.xml.rels"])
        self.pages = pages
        self.toc = []
        self.content = []
        self.counter = 0
        self.eq_count = 0

    def tag(self, name):
        prefix, local = name.split(":")
        return f"{{{self.ns[prefix]}}}{local}"

    def sub(self, element, tag_name, **attributes):
        child = ET.SubElement(element, self.tag(tag_name))
        for key, value in attributes.items():
            child.set(self.tag("w:"+key), str(value))
        return child

    def find(self, e, query):
        return e.xpath(query, namespaces=self.ns)

    def paragraph(self, source, value):
        p = deepcopy(source)
        fmt = self.find(p, "./w:r[w:t]/w:rPr")
        for child in list(p):
            if child.tag != self.tag("w:pPr"):
                p.remove(child)
        run = self.sub(p,"w:r")
        if fmt:
            run.append(deepcopy(fmt[0]))
        self.sub(run,"w:t").text=value
        return p

    def heading(self, title, level):
        text = re.sub(r"^(?:[一二三四五六]、|\d+\.\d+ )", "", title)
        ref = title=="参考文献"
        p = self.paragraph(self.original[216 if ref else (50 if level==1 else 51)],text)
        if level==2:
            label = self.find(p, "./w:r/w:t")[0]
            label.text=" "+text
            label.set("{http://www.w3.org/XML/1998/namespace}space","preserve")
        n = len(self.toc)+1
        anchor = f"DepthSection{n}"
        p.insert(1,self.sub(p,"w:bookmarkStart",id=n,name=anchor))
        self.sub(p,"w:bookmarkEnd",id=n)
        pr = p.find("w:pPr",self.ns)
        self.sub(pr,"w:keepNext")
        if ref:
            self.sub(pr,"w:pageBreakBefore")
        entry = deepcopy(self.original[20 if level==1 else 21])
        link = self.find(entry,"./w:hyperlink")[0]
        link.set(self.tag("w:anchor"),anchor)
        runs = self.find(link,"./w:r")
        before_tab=True
        for run in runs:
            if self.find(run,"w:tab"):
                before_tab=False
            if before_tab:
                link.remove(run)
        label=deepcopy(runs[0])
        for t in self.find(label,"w:t"): t.text=title
        link.insert(0,label)
        for t in self.find(link,".//w:instrText"):
            t.text=f" PAGEREF {anchor} \\h "
        self.find(link,"./w:r/w:t")[-1].text=str(self.pages.get(title,1))
        self.toc.append(entry)
        self.content.append(p)

    def add_rel(self, target, kind):
        self.counter+=1
        rid=f"rIdDepth{self.counter}"
        ET.SubElement(self.rels,f"{{{REL}}}Relationship",Id=rid,Target=target,Type=f"{OFFICE}/{kind}")
        return rid

    def picture(self, filename, caption):
        data=(ROOT/filename).read_bytes()
        target="media/depth_"+Path(filename).name
        self.parts["word/"+target]=data
        rid=self.add_rel(target,"image")
        p=deepcopy(self.original[213])
        self.find(p,".//a:blip")[0].set(self.tag("r:embed"),rid)
        w,h=Image.open(io.BytesIO(data)).size
        cx=min(4100000 if filename.endswith("test.png") else 5650000, int((3150000 if filename.endswith("holdout.png") else 3800000)*w/h))
        for e in self.find(p,".//wp:extent|.//a:xfrm/a:ext"):
            e.set("cx",str(cx)); e.set("cy",str(round(cx*h/w)))
        self.find(p,".//wp:docPr")[0].set("id",str(1000+self.counter))
        self.sub(p.find("w:pPr",self.ns),"w:keepNext")
        self.content.extend([p,self.paragraph(self.original[75],caption)])

    def table(self, rows):
        template=self.original[59]
        tbl=deepcopy(template)
        for old in self.find(tbl,"w:tr"):
            tbl.remove(old)
        grid=self.find(tbl,"w:tblGrid")[0]
        widths=[9000//len(rows[0])]*len(rows[0])
        if rows[0][0]=="阶段":
            widths=[1400,2600,1800,3200]
        for col in list(grid): grid.remove(col)
        for width in widths: self.sub(grid,"w:gridCol",w=width)
        for i,row in enumerate(rows):
            tr=deepcopy(self.find(template,"w:tr")[0 if i==0 else 1])
            cells=self.find(tr,"w:tc")
            for cell in cells: tr.remove(cell)
            if not i:
                pr=tr.find("w:trPr",self.ns)
                if pr is None: pr=self.sub(tr,"w:trPr"); tr.insert(0,pr)
                self.sub(pr,"w:tblHeader")
            for j,value in enumerate(row):
                tc=deepcopy(cells[min(j,len(cells)-1)])
                self.find(tc,"w:tcPr/w:tcW")[0].set(self.tag("w:w"),str(widths[j]))
                p=self.find(tc,"w:p")[0];tc.replace(p,self.paragraph(p,value))
                tr.append(tc)
            tbl.append(tr)
        self.content.append(tbl)

    def equation(self, value, filename):
        self.eq_count+=1
        # Mathtype 7 MTEF5. Retain the template's encoding tables, font/style
        # definitions and full-size LINE header. Replace the mathematical records.
        blob=io.BytesIO(self.parts["word/embeddings/oleObject23.bin"])
        with olefile.OleFileIO(blob,write_mode=True) as obj:
            orig=obj.openstream("Equation Native").read()
            marker=bytes.fromhex("0a010010000000000000000f01")
            pos=orig.index(marker)+len(marker)
            chars=bytearray()
            for c in value:
                face=0x88 if c.isdigit() else (0x83 if c in "PXFEL" else 0x82)
                chars.extend(bytes([2,0,face])+struct.pack("<H",ord(c)))
            new=bytearray(orig[:pos]+chars+b"\x00\x00")
            struct.pack_into("<I",new,8,len(new)-28)
            size=len(orig)
            if len(new)>size: raise ValueError("Equation exceeds template stream")
            obj.write_stream("Equation Native",bytes(new).ljust(size,b"\x00"))
            embedded=blob.getvalue()
        target=f"embeddings/depthEquation{self.eq_count}.bin"
        self.parts["word/"+target]=embedded
        rid=self.add_rel(target,"oleObject")
        # Word and lightweight DOCX viewers can disable legacy VML/OLE previews.
        # Store a normal inline DrawingML picture as the always-visible equation.
        data=(ROOT/filename).read_bytes()
        preview=Image.open(io.BytesIO(data))
        target=f"media/depthEquation{self.eq_count}.png"
        self.parts["word/"+target]=data
        pic_id=self.add_rel(target,"image")
        p=deepcopy(self.original[53])
        shape=self.find(p,".//v:shape")[0]
        sid=f"_x0000_i{3000+self.eq_count}"
        shape.set("id",sid)
        shape.set("style",f"width:{preview.width*72/400:.2f}pt;height:{preview.height*72/400:.2f}pt")
        icon_target="media/mathTypeEdit.png"
        if "word/"+icon_target not in self.parts:
            icon=Image.new("RGB",(72,40),"white")
            draw=ImageDraw.Draw(icon)
            draw.rounded_rectangle((1,1,70,38),radius=6,outline="#7C8790",width=2)
            font=ImageFont.truetype("DejaVuSans.ttf",24)
            draw.text((36,20),"MT",anchor="mm",font=font,fill="#465260")
            buf=io.BytesIO()
            icon.save(buf,"PNG")
            self.parts["word/"+icon_target]=buf.getvalue()
        shape.set("style","width:13pt;height:7.2pt")
        self.find(shape,"v:imagedata")[0].set(self.tag("r:id"),self.add_rel(icon_target,"image"))
        ole=self.find(p,".//o:OLEObject")[0]
        ole.set(self.tag("r:id"),rid);ole.set("ShapeID",sid);ole.set("ObjectID",f"_{910000+self.eq_count}")
        runs=self.find(p,"./w:r")
        for run in runs[3:]:
            p.remove(run)
        # A compact visible edit badge avoids duplicating the formula in readers
        # that render both DrawingML pictures and legacy OLE previews.
        edit_run=runs[1]
        position=edit_run.find("w:rPr/w:position",self.ns)
        if position is not None: position.getparent().remove(position)
        obj=edit_run.find("w:object",self.ns)
        obj.set(self.tag("w:dxaOrig"),"260")
        obj.set(self.tag("w:dyaOrig"),"144")
        drawing=deepcopy(self.find(self.original[213],".//w:drawing")[0])
        self.find(drawing,".//a:blip")[0].set(self.tag("r:embed"),pic_id)
        for ext in self.find(drawing,".//wp:extent|.//a:xfrm/a:ext"):
            ext.set("cx",str(round(preview.width*914400/400)))
            ext.set("cy",str(round(preview.height*914400/400)))
        prop=self.find(drawing,".//wp:docPr")[0]
        prop.set("id",str(5000+self.eq_count))
        prop.set("name",f"Equation {self.eq_count}")
        prop.set("descr",value)
        run=self.sub(p,"w:r")
        run.append(drawing)
        runs[1].addprevious(run)
        # Let Word grow this paragraph to fit fractions and summation limits.
        pr=p.find("w:pPr",self.ns)
        self.sub(pr,"w:spacing",line="260",lineRule="auto")
        self.sub(pr,"w:snapToGrid",val="0")
        number=self.sub(self.sub(p,"w:r"),"w:t")
        number.text=f"({self.eq_count}) "
        number.set("{http://www.w3.org/XML/1998/namespace}space","preserve")
        p.append(edit_run)
        self.content.append(p)

    def save(self, path):
        for e in list(self.body): self.body.remove(e)
        for i in range(20):
            e=deepcopy(self.original[i])
            if i==2: e=self.paragraph(e,"")
            if i==10: e=self.paragraph(e,TITLE)
            self.body.append(e)
        for e in [*self.toc,deepcopy(self.original[48]),deepcopy(self.original[49]),*self.content,deepcopy(self.original[-1])]:
            self.body.append(e)
        for i, paragraph in enumerate(self.find(self.body, ".//w:p"),1):
            attr=self.tag("w14:paraId")
            if attr in paragraph.attrib: paragraph.set(attr,f"{i+40000:08X}")
        self.parts["word/document.xml"]=xml(self.doc)
        ids={v for el in self.doc.iter() for k,v in el.attrib.items() if k.startswith("{"+OFFICE+"}")}
        for rel in list(self.rels):
            if rel.get("Id") not in ids and rel.get("Type").split("/")[-1] in {"oleObject","image","hyperlink"}:
                self.rels.remove(rel)
        self.parts["word/_rels/document.xml.rels"]=xml(self.rels)
        for key,data in list(self.parts.items()):
            if re.fullmatch(r"word/header\d+\.xml",key):
                s=data.decode().replace("机器学习点云分类技术报告",TITLE).replace("北京航空航天大学毕业设计（论文）",TITLE)
                self.parts[key]=s.encode()
        # Keep header logos, remove old illustrations and equation binaries.
        used=set()
        for key,data in self.parts.items():
            if key.endswith(".rels"):
                base=posixpath.dirname(posixpath.dirname(key))
                for r in ET.fromstring(data):
                    used.add(posixpath.normpath(posixpath.join(base,r.get("Target"))))
        with ZipFile(path,"w",ZIP_DEFLATED) as archive:
            for key,data in self.parts.items():
                if key.startswith(("word/embeddings/","word/media/")) and key not in used: continue
                archive.writestr(key,data)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pages",type=Path,default=ROOT/"outputs/report_pages.json")
    args=parser.parse_args()
    doc=Template(json.loads(args.pages.read_text()) if args.pages.exists() else {})
    md=(ROOT/(TITLE+".md")).read_text()
    for block in md.split("\n\n"):
        s=block.strip()
        if not s or s.startswith(("# ", "- [")) or s in ("2026 年 12 月","**目录**"):continue
        if s.startswith("### "):doc.heading(s[4:],2)
        elif s.startswith("## "):doc.heading(s[3:],1)
        elif "(pic/equations/eq" in s:
            value, filename, num = re.fullmatch(r"!\[(.*)\]\((pic/equations/eq\d+.png)\)\s*（(\d+)）",s).groups()
            if int(num)!=doc.eq_count+1:
                raise ValueError("Unexpected equation order")
            doc.equation(value, filename)
        elif s.startswith("!["):
            alt,path=re.fullmatch(r"!\[(.*?)\]\((.*?)\)",s).groups()
            doc.picture(path,alt)
        elif s.startswith("|"):
            rows=[[v.strip() for v in line.strip("|").split("|")] for line in s.splitlines()]
            doc.table([rows[0],*rows[2:]])
        else:
            template=58 if re.match(r"表 \d",s) else (217 if s.startswith("［") else 57)
            p=doc.paragraph(doc.original[template],s)
            if template==57:doc.sub(p.find("w:pPr",doc.ns),"w:widowControl")
            if template==58:doc.sub(p.find("w:pPr",doc.ns),"w:keepNext")
            if template==217:
                pr=p.find("w:pPr",doc.ns)
                num=pr.find("w:numPr",doc.ns)
                if num is not None:pr.remove(num)
            doc.content.append(p)
    doc.save(ROOT.parent/(TITLE+".docx"))

if __name__=="__main__":
    main()
