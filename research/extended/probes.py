"""Counterfactual controlled English contexts, with zero model dependencies."""
import hashlib
import json

NAMES = [("Mia","Ben"),("Lily","Sam"),("Tom","Jane"),("Lucy","Max"),("Anna","Jack"),("May","Leo"),
         ("Zoe","Dan"),("Emma","Finn"),("Rose","Nick"),("Nora","Will"),("Grace","John"),("Beth","Luke")]
OBJECTS = [("kite","ball"),("hat","coat"),("cup","bowl"),("boat","car"),("sock","shoe"),("book","bag"),
           ("leaf","shell"),("star","moon"),("box","jar"),("bear","duck"),("drum","bell"),("cake","plum")]
COLORS = [("red","blue"),("green","yellow"),("pink","purple"),("black","white")]
PLACES = [("box","jar"),("basket","bag"),("cup","bowl"),("drawer","chest")]


def cases():
    result=[]
    for i,((a,b),(x,y)) in enumerate(zip(NAMES,OBJECTS)):
        c,d=COLORS[i%4]
        u,v=PLACES[i%4]
        pairs=[
          ("color",c,d,lambda c,d:f"{a} painted the {x} {c} and the {y} {d}. The color of the {x} was"),
          ("recipient",b,a,lambda b,a:f"{a} and {b} met at the park. {a} gave a coin to {b} as a present. The coin now belonged to"),
          ("destination",v,u,lambda v,u:f"The button was moved from the {u} to the {v}. At the end, the button was in the"),
          ("negation",y,x,lambda y,x:f"The {x} got wet in the rain, but the {y} did not. The one that stayed dry was the")]
        for task,gold,foil,make in pairs:
            left,right=make(gold,foil),make(foil,gold)
            result.append(dict(id=f"{task}-{i+1:02}",task=task,contexts=[left,right],answers=[gold,foil]))
    return result


def digest():
    return hashlib.sha256(json.dumps(cases(),sort_keys=True).encode()).hexdigest()


if __name__=="__main__":
    print(len(cases()),digest())
