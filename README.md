# SLM vs LLMs

- Train fo specific task e.g methamatics but i want u to speak english
    - search for patterns
    what if words are not in blogs?
        - i need model probablistics one
        e.g in physics we have Force model other
        - in our case we need Large language models
            - because we have billions of params
                - Linear model have few params for classification
                - next word is probablistic prediction

- LLM
    - billions of params
    - next token prediction at a time do it probabilistic manner
    - https://colab.research.google.com/drive/1CENHxA-yCpMt36QbNsmbqYALqgcDnpK3?usp=sharing

    Why do LLM0s to be so large?
        - Accuracy increased with the time
        - Scaling law 
        why increase or scaling?
            - emerging propertise
            - thats why companies want big models to train
            - model learning :
                - language
                - form of language
                - meaning language
                - e.g i am not teaching grammer to model explicitly
                    dont you find very interesting?
                    - "blue electrons eat fish" but LLM does not generate this
                    why ?
                        - because it is not meanigful
                - BY DEFAULT
                    - they learn:
                        - form
                        - meaning

LLM --> size
    - Emerging behaviour applied after certian point

SLM
- Language -> Data set --> 100B params --> philosophy of LLMs
- people challenge this
    what if i have specific dataset?
    - can small version enough to teach the model about language
        - params 10M - 100M?
            - what exactly params?
                - Tunable nobes i will adjust these
                - Reduction 100B to 100M?
    still understand:
        - Form
        - Meaning

    Changes: 
        - smart way of creating specific datset
        - less number of params


Do u need all data in workd?
    - to predict grammer, etc
    - paper in screenshot
    - we can create synthetic dataset tiny stories they much smaller 
    - they upload it huggung face
    - https://huggingface.co/datasets/roneneldan/TinyStories
    - there are two million stories
    - we teach language model form and meaning
    - Healthcare data we can also applied same concept
    - Financial sector as well same concept applied

LLM can reduce to SLM
    - no we need specific data
    - for healthcare we need only health record not physics

How Acquire Dataset?
    - u need specific data for specific domain

Word based Tokens disadvantages:
    - so much words
    - unknow words
    - vocab size : number of words

Character level based Tokens disadvantages:
    - loose meanings of words
    - destroying essence of human language
    - context problem : soon run out of context

Subword: character level + word base
    - drived from byte pair encoding
    - https://vizuara.substack.com/p/understanding-byte-pair-encoding

    Steps:
        - char table and freq
        - looks pair of character has most freq.
        - merge them
        - do it again and again
        - lowest --> est  seperate token 
        - tokenisation --> isation occurs alot
        - lowest highest lightest --> est is root has suffix
        - frequently occur tokens has one sperate token
        - tiktokenizer
        - check:
        - https://tiktokenizer.vercel.app/
        One day, a little girl named Lily found a needle in her room. She knew it was difficult to play with it because it was sharp. Lily wanted to share the needle with her mom, so she could sew a button on her shirt.
        GPT2 not good in python coding
        - Blog : necerracy and neglected evil vizura blog see it
        - tokens downloaded in very efficient matter
        - token ids into batches --> Train Bin --> similarly transfer last batch
        - np.memmap

Result :
    Train.bin File Val.bin File --> contains token ids



Pipeline :
    - we want next token to predict
    BPE Reqs:
        - fix context window : i.e model look to words at a time --> its just input output pairs
        - batch size 
        - 1 batch --> randomly have different input output pairs
        - Stride we skip
        - in gpt we have 1024 context window size
        - datasize/ batchsize ==> batchsize needed
        - ix : pic
        - remove last sequence or pad
Check :
    - https://colab.research.google.com/drive/1k4G3G5MxYLxawmPfAknUN7dbbmyqldQv?usp=sharing
    - remove memmap takes lot of time then
    - understand getbach function 
        - block_size = context_size
        - output is input shifted by 1
        - xpin locks memory of tensor in Ram becaue we need to transfer fast to GPU
        - non_blocking =true : we need to check it
