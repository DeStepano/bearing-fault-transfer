"""Send real CSVs through localhost and compare with direct predictions."""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")
import torch
from gradio_client import Client, handle_file
import app


def check():
    torch.set_num_threads(2)
    demo=app.build()
    try:
        _,url,_=demo.launch(share=False,server_name="127.0.0.1",prevent_thread_lock=True,max_file_size="16mb")
        client=Client(url,verbose=False)
        cases=[(f"team_{i}",64000,"Paderborn",m) for i in range(4) for m in (0,1)]
        cases += [("KI05",12000,"Paderborn",2),("cwru_112",48000,"CWRU",0),("cwru_112",48000,"CWRU",1),("cwru_112",48000,"CWRU",2)]
        for name,rate,corpus,m in cases:
            path=f"outputs/examples/{name}.csv"
            r,sensors=client.predict(handle_file(path),rate,corpus,app.METHODS[m],api_name="/predict")
            expected,names=app.classify(path,rate,corpus,app.METHODS[m])
            assert r["label"]==max(expected,key=expected.get) and names==sensors
            assert len(r["confidences"])==len(expected)
            for conf in r["confidences"]:
                assert abs(expected[conf["label"]]-conf["confidence"])<1e-5
            print(name,m,r["label"],sensors,flush=True)
    finally:
        demo.close()


if __name__=="__main__":
    check()
